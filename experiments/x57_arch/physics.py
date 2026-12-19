"""Process-local extensions of the versioned X-57 worker. No installed source edits."""
import math
from copy import deepcopy
from dataclasses import replace
from functools import wraps
import sys
import traceback
import numpy as np

from . import hardware, integration
from .domain import R3, R3_SPAN, R3_DIAMETER, DUAL, ASSUMPTIONS, installed, layout, mass, project, sizing, stations, stopped_area

require=mass.require


def diagnosed(fn):
    # The legacy evaluator converts exceptions to status codes. Keep the stack locally.
    @wraps(fn)
    def dispatch(*args,**kwargs):
        try:
            return fn(*args,**kwargs)
        except Exception:
            traceback.print_exc()
            raise
    return dispatch


def wing_sections(wing, task):
    """Synchronize actual section geometry before RCAIDE creates the dry VLM surrogate."""
    rows=task["stations"]
    segs=list(wing.segments)
    require([s.tag for s in segs]==["inboard","outboard","winglet","tip"],"Unknown wing topology")
    root=rows[0]["chord_m"]
    for s,row in zip(segs,rows):
        s.percent_span_location=row["eta"]
        s.root_chord_percent=row["chord_m"]/root
        s.twist=math.radians(row["twist_deg"])
        s.dihedral_outboard=math.radians(row["dihedral_deg"])
        s.sweeps.quarter_chord=math.radians(row["sweep_deg"])
    wing.chords.root=root
    wing.chords.tip=rows[-1]["chord_m"]
    wing.taper=wing.chords.tip/root


def check_wing(wing, task):
    actual=[]
    for s in wing.segments:
        actual.append(dict(eta=float(s.percent_span_location),
                           chord_m=float(wing.chords.root*s.root_chord_percent),
                           twist_deg=math.degrees(float(s.twist)),
                           sweep_deg=math.degrees(float(s.sweeps.quarter_chord)),
                           dihedral_deg=math.degrees(float(s.dihedral_outboard))))
    require(len(actual)==4 and all(abs(r[k]-v)<1e-7 for r,t in zip(actual,task["stations"])
                                   for k,v in t.items()),"Requested and realized wing differ")
    require(abs(wing.thickness_to_chord-task["candidate"]["continuous"]["thickness_to_chord"])<1e-8,
            "Mismatched airfoil thickness")
    return actual


def append_auxiliary(evaluator,config,template,aux,task):
    """Size a separate low-speed BEM propulsor family. No division of cruise design thrust."""
    c=task["point"]["continuous"]
    d=task["point"]["discrete"]
    net=evaluator._network(config)
    ref=evaluator._reference_propulsor(template)
    main=list(net.propulsors)
    require(len(main)==2,"Unexpected cruise group")
    diam=c["lift_diameter"]
    scale=diam/(2*float(ref.rotor.tip_radius))
    for i,y in enumerate(aux):
        p=deepcopy(ref)
        p.tag=f"lift_prop_{i}"
        origin=[[float(ref.rotor.origin[0][0]), y, float(ref.rotor.origin[0][2])]]
        for item in (p,p.rotor,p.motor,p.nacelle,p.electronic_speed_controller):
            item.origin=deepcopy(origin)
        r=p.rotor
        r.tag=f"lift_rotor_{i}"
        r.tip_radius=diam/2
        r.hub_radius=float(ref.rotor.hub_radius)*scale
        r.number_of_blades=int(d["lift_blades"])
        r.cruise.design_angular_velocity=c["lift_rpm"]*evaluator.Units.rpm
        probe=task.get("hardware_probe",{})
        r.cruise.design_thrust=probe.get("each_N",ASSUMPTIONS["auxiliary_thrust_N"])
        r.cruise.design_altitude=ASSUMPTIONS["auxiliary_design_altitude_m"]
        r.cruise.design_freestream_velocity=ASSUMPTIONS["auxiliary_design_speed_mps"]
        r.cruise.design_power=None
        p.nacelle.length*=scale
        p.nacelle.diameter*=scale
        p.nacelle.areas.wetted*=scale**2
        for s in p.nacelle.segments:
            s.width*=scale
            s.height*=scale
        if probe.get("revised"):
            hardware.resize(p.nacelle,probe["nacelle_m"])
        evaluator.design_electric_rotor(p)
        net.propulsors.append(p)
    plan=config._lsbo_propulsion_layout
    plan.update(layout=DUAL,y_positions_m=plan["y_positions_m"]+aux,count=len(aux)+2,
                lift_diameter_m=diam,lift_rpm=c["lift_rpm"],
                total_disk_area_m2=plan["total_disk_area_m2"]+len(aux)*math.pi*diam**2/4)
    plan["constraints"]={k:task["precheck"][k] for k in plan["constraints"]}
    bus=next(iter(net.busses.values()))
    bus.assigned_propulsors=[[p.tag for p in main],[p.tag for p in net.propulsors if p.tag.startswith("lift_prop_")]]


def phase_command(tag,c):
    if tag == "ICA" and "lift_total_N" in c:
        from .domain import R2_ICA
        return R2_ICA
    return c["depart_command"] if tag=="DER" else c["climb_command"] if tag=="ICA" else 0.


def duty(command,nominal,input_v):
    """A unit command requests the motor design voltage, not full DC-link voltage."""
    source=np.asarray(input_v,dtype=float)
    require(0<=command<=1 and math.isfinite(nominal) and nominal>0 and source.size and
            np.all(np.isfinite(source)) and np.min(source)>0,"Invalid auxiliary voltage reference")
    ratio=command*nominal/source
    require(np.max(ratio)<=1,"Unreachable auxiliary voltage request")
    return ratio


def drive_row(prop,energy,cmd):
    controller=energy.modulators[prop.electronic_speed_controller.tag]
    nominal=float(prop.motor.nominal_voltage)
    source=np.asarray(controller.inputs.voltage,dtype=float)
    ratios=duty(cmd,nominal,source)
    require(np.allclose(energy.propulsors[prop.tag].throttle,ratios,rtol=1e-8,atol=1e-9) and
            np.allclose(controller.throttle,ratios,rtol=1e-8,atol=1e-9) and
            np.allclose(controller.outputs.voltage,cmd*nominal,rtol=1e-8,atol=1e-8),
            "Auxiliary voltage tracking mismatch")
    rotor=energy.converters[prop.rotor.tag]
    return dict(tag=prop.tag,nominal_V=nominal,dc_min_V=float(source.min()),dc_max_V=float(source.max()),
                duty_min=float(ratios.min()),duty_max=float(ratios.max()),
                actual_mean_V=float(np.mean(controller.outputs.voltage)),
                rpm_mean=float(np.mean(rotor.omega)*30/math.pi),
                input_mean_W=float(np.mean(controller.inputs.power)))


def apply_controls(seg,net,primary,aux,cmd,drag,attempts,rate=0.):
    from problems.x57.dep_groups import add_stopped_drag, set_commands
    old=seg.process.iterate.unknowns.network
    def control(s):
        old(s)
        energy=s.state.conditions.energy
        if cmd:
            for tag in aux:
                prop=net.propulsors[tag]
                source=energy.modulators[prop.electronic_speed_controller.tag].inputs.voltage
                nominal=float(prop.motor.nominal_voltage)
                ratios=duty(cmd,nominal,source)
                template=energy.propulsors[primary[0]].throttle
                energy.propulsors[tag].throttle=np.broadcast_to(ratios,np.shape(template)).copy()
                if s.tag not in attempts:
                    attempts[s.tag]=dict(command=cmd,nominal_V=nominal,input_V=float(np.mean(source)),
                                         duty=float(np.mean(ratios)),target_V=nominal*cmd,
                                         scope="first_control_application_before_trim")
        else:
            set_commands(s,primary,aux,dict(state="stopped",throttle_ratio=0.),net.propulsors)
    seg.process.iterate.unknowns.network=control
    native=seg.process.iterate.conditions.aerodynamics
    def aero(s):
        native(s)
        if rate:
            integration.trim(s,rate)
        add_stopped_drag(s,drag)
    seg.process.iterate.conditions.aerodynamics=aero


def schedule(nexus,task,diagnostics,audit):
    from problems.x57.dep_groups import SEGMENTS
    mission=nexus.missions.base_mission
    folded=stopped_area(task["point"])*task.get("cost_probe",{}).get("retain_drag",1)
    if "hardware_probe" in task:
        folded=task["hardware_probe"]["folded_m2"]
    original=mission.process.initialize.energy
    c=task["point"]["continuous"]
    @diagnosed
    def initialize(m):
        require(tuple(s.tag for s in m.segments.values())==tuple(SEGMENTS),"Group phase order")
        jobs=[]
        for seg in m.segments.values():
            require(not any(getattr(seg.flight_dynamics,k,False) for k in ("moment_x","moment_y","moment_z")),
                    "Group adapter requires force-only trim")
            seg.analyses.energy=deepcopy(seg.analyses.energy)
            net=next(iter(seg.analyses.energy.vehicle.networks.values()))
            bus=next(iter(net.busses.values()))
            aux=[p.tag for p in net.propulsors if p.tag.startswith("lift_prop_")]
            main=[p.tag for p in net.propulsors if p.tag not in aux]
            require(len(main)==2 and len(aux)==task["point"]["discrete"]["lift_count"],"Missing installed group")
            cmd=phase_command(seg.tag,c)
            bus.assigned_propulsors=[main]+([aux] if cmd else [])
            for prop in net.propulsors:
                prop.active=bool(cmd or prop.tag in main)
            seg.assigned_control_variables.throttle.assigned_propulsors=[main]
            drag=0. if cmd else folded
            jobs.append((seg,net,main,aux,cmd,drag))
        original(m)
        for args in jobs:
            apply_controls(*args,audit["drive_attempts"],rate=integration.fraction(task,args[0].tag))
    mission.process.initialize.energy=initialize
    diagnostics["propulsion_research"]["phase_policy"]="lift_on_DER_ICA_only"
    audit["drive_attempts"]={}
    audit["phases"]=[]
    @diagnosed
    def check(seg):
        energy=seg.state.conditions.energy
        net=next(iter(seg.analyses.energy.vehicle.networks.values()))
        cmd=phase_command(seg.tag,c)
        powers=[]
        drives=[]
        for p in net.propulsors:
            if not p.tag.startswith("lift_prop_"):
                continue
            rotor=energy.converters[p.rotor.tag]
            esc=energy.modulators[p.electronic_speed_controller.tag]
            drives.append(drive_row(p,energy,cmd))
            if "hardware_probe" in task and cmd:
                power=np.asarray(rotor.power,dtype=float).reshape(-1)
                omega=np.asarray(rotor.omega,dtype=float).reshape(-1)
                require(power.size==omega.size and np.min(omega)>0 and
                        np.isfinite(power+omega).all(),"Invalid shaft history")
                drives[-1].update(peak_W=float(power.max()),peak_Nm=float((power/omega).max()))
            elif "hardware_probe" in task:
                drives[-1].update(peak_W=0.,peak_Nm=0.)
            if not cmd:
                require(all(np.allclose(v,0.) for v in (rotor.power,rotor.omega,rotor.thrust,esc.inputs.power)),
                        "Stopped propulsor generating thrust or consuming power")
            else:
                require(np.min(rotor.power)>0 and np.min(esc.inputs.power)>0,"No active shaft power")
            powers.append(np.asarray(esc.inputs.power))
        require(len(powers)==task["point"]["discrete"]["lift_count"],"Lost lift group")
        drag=seg.state.conditions.aerodynamics.coefficients.drag.dep_stopped_rotors
        area=float(seg.analyses.aerodynamics.vehicle.reference_area)
        cda=0. if cmd else folded
        require(np.allclose(drag,cda/area),"Stopped drag not in trim")
        audit["phases"].append(dict(segment=seg.tag,command=cmd,drives=drives,mean_auxiliary_W=float(np.mean(sum(powers))),
                                    residual_CdA_m2=cda))
        if "nacelle_probe" in task or "hardware_probe" in task:
            from .nacelle import observe
            audit["phases"][-1]["aero"]=observe(seg,task)
        if "installed_drag" in task:
            audit["phases"][-1]["installed_drag"]=integration.audit(seg,integration.fraction(task,seg.tag))
    for seg in mission.segments.values():
        seg.process.post_process["arch_group_check"]=check


def dispatch_and_span(constraints, physical, task=None):
    """One process per flight. Keep the frozen worker and battery audit intact."""
    from functools import partial
    from ra_lsbo.x57_energy_stop import DISPATCH_WH, dispatch_cap, first_crossing, stopped_metrics
    stop_wh=dispatch_cap(task) if task is not None else DISPATCH_WH
    physical.first_crossing=partial(first_crossing,cap_wh=stop_wh)
    physical.stopped_metrics=partial(stopped_metrics,cap_wh=stop_wh)
    native=constraints.design_constraints
    def common(c,d):
        span=math.sqrt(c["wing_area"]*c["aspect_ratio"])
        return dict(native(c,d),span_min=R3_SPAN-span)
    constraints.design_constraints=common


def common_span(evaluator):
    evaluate=evaluator.evaluate_candidate
    def assess(*args,**kwargs):
        result=evaluate(*args,**kwargs)
        if result.status not in ("ok","constraint_violation"):
            return result
        constraints=dict(result.constraints,span_min=R3_SPAN-result.metrics["span_m"])
        ok=math.isfinite(result.mission_energy_Wh) and all(g<=0 for g in constraints.values())
        return replace(result,feasible=ok,constraints=constraints,status="ok" if ok else "constraint_violation")
    evaluator.evaluate_candidate=assess


def install(task,audit):
    from problems.x57 import propulsion_research as pr, section_consistency as sec, dep_diagnostics
    from problems.x57 import mission_slipstream as slip, problem
    revision=task.get("study_revision")
    if revision==R3:
        from problems.x57 import constraints
        import run_x57_energy_stop_worker as physical
        dispatch_and_span(constraints,physical,task)
    point=task["point"]
    settings=task["config"]["geometry"]
    require(project(point)==(task["candidate"],task["payload_kg"]) and stations(point)==task["stations"]
            and hardware.check_task(task,installed(point,settings,revision))==task["installed"],"Changed installed hardware")
    plan,aux,checks=layout(point,settings,revision)
    require(checks==task["precheck"] and max(checks.values())<=0,"Worker clearance mismatch")
    # Only nominal 65-215 needs an additional t/c value beyond the v49 0.14 endpoint.
    tc=task["candidate"]["continuous"]["thickness_to_chord"]
    schema=problem.variable_schema
    def variables(config):
        result=schema(config)
        for v in result:
            if v["name"]=="thickness_to_chord":
                v["bounds"]=[.09,.15]
            if revision==R3 and v["name"]=="tip_prop_diameter":
                v["bounds"]=[R3_DIAMETER,v["bounds"][1]]
        return result
    problem.variable_schema=variables
    def synchronize(candidate):
        before=[]
        for config in candidate.vehicle_configurations:
            wing=config.wings.main_wing
            before.append(dict(config=config.tag,wing_tc=float(wing.thickness_to_chord)))
            wing.thickness_to_chord=tc
            for s in wing.segments:
                s.thickness_to_chord=tc
        return tc,before
    sec.synchronize=synchronize
    collect_original=dep_diagnostics.collect
    @diagnosed
    def collect(candidate,evaluator,report):
        if aux:
            tags=[f"lift_prop_{i}" for i in range(len(aux))]
            report["dep_group_schedule"]=dict(phases=[
                dict(segment=r["segment"],auxiliary=tags,state="active" if r["command"] else "stopped")
                for r in audit["phases"]],audit_status="passed" if audit["phases"] else "missing")
        try:
            collect_original(candidate,evaluator,report)
        except ValueError as error:
            from . import failures
            if str(error)==failures.MESSAGE and task.get("study_revision")==R3:
                try:
                    audit["power_chain_failure"]=failures.capture(candidate,evaluator)
                except Exception:
                    # Never replace the frozen evaluator's exception with an audit error.
                    traceback.print_exc()
            raise
        report["dep_diagnostics"].update(high_lift_operating_group_implemented=bool(aux),
            variable_installed_propulsion_mass_implemented=True,
            mass_assumptions="preliminary_sensitivity_only")
    dep_diagnostics.collect=collect
    original=pr.install
    def design(evaluator,nexus,diagnostics,options):
        legacy=sys.modules["design_space"]
        legacy.CONTINUOUS_SPECS=tuple(replace(v,upper=.15) if v.name=="thickness_to_chord" else v
                                      for v in legacy.CONTINUOUS_SPECS)
        if revision==R3:
            common_span(evaluator)
            legacy.CONTINUOUS_SPECS=tuple(replace(v,lower=R3_DIAMETER) if v.name=="tip_prop_diameter" else v
                                          for v in legacy.CONTINUOUS_SPECS)
        rebuild=evaluator.rebuild_propulsors
        @diagnosed
        def build(config,template,d,c):
            require(c["thickness_to_chord"]==tc,"Thickness clipped")
            if revision==R3 and d["prop_layout"]=="wingtip":
                require(c["tip_prop_diameter"]==point["continuous"]["tip_prop_diameter"],"Main diameter clipped")
            rebuild(config,template,d,c)
            if aux:
                append_auxiliary(evaluator,config,template,aux,task)
        evaluator.rebuild_propulsors=build
        original(evaluator,nexus,diagnostics,options)
        diagnostics["propulsion_research"]["propulsion_mass_policy"]="relative_installed_sensitivity_v1"
        native=nexus.procedure.simple_sizing
        @diagnosed
        def resize(candidate):
            from RCAIDE.Library.Methods.Geometry.Planform import wing_segmented_planform
            result=native(candidate)
            for config in candidate.vehicle_configurations:
                wing=config.wings.main_wing
                wing_sections(wing,task)
                # Discard the nonzero template wetted area. LEADS 1.2.1 retains it by default.
                wing.areas.wetted=0.
                wing_segmented_planform(wing)
                panels=list(wing.segments)[:-1]
                require(abs(sum(s.areas.reference for s in panels)-wing.areas.reference)<1e-6,
                        "Segment planform and reference area differ")
                # segment_properties uses projected widths. Only the wetted area follows cant.
                for seg in panels:
                    seg.areas.wetted/=math.cos(seg.dihedral_outboard)
                wing.areas.wetted=sum(s.areas.wetted for s in panels)
                check_wing(wing,task)
                require(abs(wing.areas.reference-point["continuous"]["wing_area"])<1e-6,"Area changed")
            base=candidate.vehicle_configurations.base
            audit["realized_sections"]=check_wing(base.wings.main_wing,task)
            props=list(evaluator._network(base).propulsors)
            audit["rotor_centres_m"]=[float(p.rotor.origin[0][1]) for p in props]
            require(np.allclose(audit["rotor_centres_m"],plan["y_positions_m"]+aux),"Rotor geometry changed")
            geo=diagnostics["propulsion_geometry"]
            require(np.allclose([float(p.rotor.tip_radius)*2 for p in props],
                    [plan["diameter_m"]]*plan["count"]+[point["continuous"]["lift_diameter"]]*len(aux)),
                    "Actual disk diameter changed")
            geo["constraints"]={k:checks[k] for k in geo["constraints"]}
            diagnostics["nonwing_mass_scope"]="relative_installed_sensitivity_v1"
            return result
        nexus.procedure.simple_sizing=resize
    pr.install=design
    mass.install(task["mode"],audit,sizing=lambda original:sizing(original,task))
    original_slip=slip.install
    def coupled(nexus,diagnostics,config):
        if aux:
            # A stopped rotor has no BEM solution. Do not interpolate its previous wake.
            old=pr.rowwise_axial_wake
            def wake(native,rotor,conditions,points,count):
                if str(getattr(rotor,"tag","")).startswith("lift_rotor_") and np.all(
                        np.asarray(conditions.omega)==0.):
                    return np.zeros((count,len(points.XC),3))
                return old(native,rotor,conditions,points,count)
            pr.rowwise_axial_wake=wake
        original_slip(nexus,diagnostics,config)
        report=diagnostics["mission_slipstream"]
        report["limitations"]=[x for x in report["limitations"] if x not in ("fixed_nonwing_mass","all_rotors_active")]
        report["limitations"].append("conceptual_component_mass_and_folded_drag")
        if aux:
            schedule(nexus,task,diagnostics,audit)
    slip.install=coupled
