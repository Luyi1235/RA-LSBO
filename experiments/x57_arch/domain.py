"""Opt-in X57 derivative. The BO schema and the aircraft actually flown are both recorded."""
import math
from dataclasses import replace
from types import FunctionType
from functools import lru_cache
import numpy as np
from experiments.x57_case_b_formal import model
from experiments.x57_case_c_payload import mass
from experiments.x57_case_c_payload.prepare import wing_model
from ra_lsbo.budget import digest
from ra_lsbo.x57_energy_stop import DISPATCH_WH

TIP, DEP, DUAL = LAYOUTS = ("wingtip", "leading_edge_distributed", "tip_plus_lift")
# Nominal t/c from the bundled section files. No independent free thickness credit.
TC = {"NACA_63_412": .12, "NACA_4412": .12, "NACA_23012": .12, "Clark_Y": .11707, "NACA_65_215": .15}
LIFT = ("lift_diameter", "lift_spread", "lift_rpm", "depart_command", "climb_command")
# Preliminary sensitivity assumptions only. These are not measured aircraft masses.
ASSUMPTIONS = dict(auxiliary_control="motor_nominal_voltage_fraction_v1",
                   reference_main_motor_kg=20., main_hardware_kg=3., main_prop_kg=5.,
                   auxiliary_motor_kg=2.34, auxiliary_hardware_kg=1.25, auxiliary_prop_kg=.65,
                   cable_kg_per_m=.12, auxiliary_reference_m=.58, folded_cda_per_disk=.006,
                   auxiliary_design_speed_mps=50., auxiliary_thrust_N=105.,
                   auxiliary_design_altitude_m=0., auxiliary_reference_rpm=5200.)


R2 = "case_b_r2"
R3 = "case_b_r3"
R3_SPAN = 9.2
R3_DIAMETER = 1.72 * .82
R3_PAYLOAD = (41., 82.)
R2_AREA = (9.5, 14.)
R2_DER = (.82, .96)
R2_ICA = .94
R2_THRUST = (420., 630.)
R2_COUNTS = (4, 8)


def variables(space, case, revision=None):
    from lsbo.space import Variable
    result=[]
    for v in space.variables:
        if v.name=="thickness_to_chord" or (case=="A" and v.name=="payload_kg"):
            continue
        if v.name=="prop_layout":
            v=replace(v,values=LAYOUTS)
        if v.name in ("tip_prop_diameter","tip_prop_rpm"):
            v=replace(v,active_when={"prop_layout": (TIP,DUAL)})
        if revision in (R2,R3) and v.name == "wing_area":
            v=replace(v,bounds=R2_AREA,default=12.)
        if revision==R3:
            if v.name=="tip_prop_diameter":
                v=replace(v,bounds=(R3_DIAMETER,v.bounds[1]))
            if v.name=="payload_kg":
                v=replace(v,bounds=R3_PAYLOAD)
        result.append(v)
    cond={"prop_layout":(DUAL,)}
    result.extend([Variable("lift_count","ordinal",8,values=R2_COUNTS if revision in (R2,R3) else (4,8,12),active_when=cond),
                   Variable("lift_blades","ordinal",5,values=(4,5),active_when=cond)])
    for name,lo,hi,ref in [
        ("lift_diameter",.45,.69,.58), ("lift_spread",.70,1.,.90),
        ("lift_rpm",4500.,5900.,5200.), ("depart_command",.82,1.,.93),
        ("climb_command",.82,1.,.94)]:
        if revision in (R2,R3):
            if name=="depart_command":
                lo,hi=R2_DER
            if name=="climb_command":
                name,lo,hi,ref="lift_total_N",*R2_THRUST,525.
        result.append(Variable(name,"continuous",ref,bounds=(lo,hi),active_when=cond))
    # Kink chord between root and virtual tip. This replaces the independent t/c coordinate.
    result.append(Variable("kink_progress","continuous",.5438,bounds=(.32,.76)))
    return result


def project(point):
    """Legacy worker receives one canonical base geometry. Extras travel in a signed task."""
    c,d=point["continuous"].copy(),point["discrete"].copy()
    c.pop("kink_progress")
    for k in LIFT:
        c.pop("lift_total_N" if k=="climb_command" and "lift_total_N" in c else k)
    for k in ("lift_count","lift_blades"):
        d.pop(k)
    if d["prop_layout"]==DUAL:
        d["prop_layout"]=TIP
    c["thickness_to_chord"]=TC[d["wing_airfoil"]]
    p=c.pop("payload_kg",41.)
    return dict(discrete=d,continuous=c),p


def layout(point,settings,revision=None):
    from problems.x57.propulsion_geometry import make_layout, clearance_constraints
    from problems.x57.constraints import design_constraints
    base,_=project(point)
    c,d=point["continuous"], point["discrete"]
    g=make_layout(base["continuous"],base["discrete"],settings)
    xs=g["y_positions_m"]
    checks={**g["constraints"], **design_constraints(base["continuous"],base["discrete"])}
    if revision==R3:
        checks["span_min"]=R3_SPAN-g["span_m"]
    aux=[]
    if d["prop_layout"]==DUAL:
        r=c["lift_diameter"]/2
        side=d["lift_count"]//2
        start=settings["fuselage_half_width_m"]+settings["min_fuselage_clearance_m"]+r
        stop=g["span_m"]/2-g["diameter_m"]/2-settings["min_disk_clearance_m"]-r
        y=np.linspace(start,start+(stop-start)*c["lift_spread"],side)
        aux=[float(v) for v in np.r_[-y[::-1],y]]
        limits=clearance_constraints(xs+aux,[g["diameter_m"]/2]*len(xs)+[r]*len(aux),
                                     g["span_m"],TIP,settings)
        checks.update(limits)
        checks["prop_wing_clearance"]=max(abs(v) for v in aux)+r+settings["min_wing_clearance_m"]-g["span_m"]/2
    return g,aux,checks


def installed(point, settings,revision=None):
    """Reference replacement. Fixed total main thrust. Motor sizing proxy proportional to torque.
    Main shaft power at design scales with design thrust for fixed reference speed.
    Rotor mass uses geometrically similar blades. Wire mass uses one-way installed run length.
    """
    g,aux,_=layout(point,settings,revision)
    a=ASSUMPTIONS
    d,c=point["discrete"],point["continuous"]
    n=g["count"]
    main=dict(motor_kg=2*a["reference_main_motor_kg"]*2700/g["rpm"],
              mount_controller_kg=n*a["main_hardware_kg"],
              propeller_kg=n*a["main_prop_kg"]*(g["diameter_m"]/1.72)**3*d["blade_count"]/3,
              cable_kg=a["cable_kg_per_m"]*sum(map(abs,g["y_positions_m"])))
    if revision==R3:
        # Common total design thrust at fixed reference speed. The power
        # requirement does not vanish as the per-motor speed increases.
        main["motor_kg"]=max(main["motor_kg"],2*a["reference_main_motor_kg"])
    extra={}
    if aux:
        ratio=c["lift_diameter"]/a["auxiliary_reference_m"]
        extra=dict(motor_kg=len(aux)*a["auxiliary_motor_kg"]*a["auxiliary_reference_rpm"]/c["lift_rpm"],
                   mount_controller_kg=len(aux)*a["auxiliary_hardware_kg"],
                   propeller_kg=len(aux)*a["auxiliary_prop_kg"]*ratio**3*d["lift_blades"]/5,
                   cable_kg=a["cable_kg_per_m"]*sum(map(abs,aux)))
    ref=2*(a["reference_main_motor_kg"]+a["main_hardware_kg"]+a["main_prop_kg"])+a["cable_kg_per_m"]*math.sqrt(14.76*10)
    return dict(main=main,lift=extra,reference_kg=ref,delta_kg=sum(main.values())+sum(extra.values())-ref)


def stations(point):
    """Piecewise linear sections. Keep projected S and AR. No fictitious upturned tip when off."""
    c,d=point["continuous"],point["discrete"]
    b=math.sqrt(c["wing_area"]*c["aspect_ratio"])
    taper=c["taper_ratio"]
    winglet=d["has_winglet"]=="yes"
    cant=c["winglet_cant_angle"] if winglet else c["dihedral"]
    # Active winglet_fraction denotes inclined panel length / projected semispan.
    e=1.-c["winglet_fraction"]*math.cos(math.radians(cant)) if winglet else .90
    eta=[0.,.5438,e,1.]
    q=1-(1-taper)*c["kink_progress"]
    ratio=[1.,q,q+(taper-q)*(e-.5438)/(1.-.5438),taper]
    integral=sum((y-x)*(ci+cj)/2 for x,y,ci,cj in zip(eta,eta[1:],ratio,ratio[1:]))
    root=c["wing_area"]/(b*integral)
    return [dict(eta=t,chord_m=root*r,twist_deg=(1-t)*c["root_twist"]+t*c["tip_twist"],
                 sweep_deg=c["quarter_chord_sweep"],dihedral_deg=angle)
            for t,r,angle in zip(eta,ratio,[c["dihedral"],c["dihedral"],cant,0.])]


def stopped_area(point):
    return (point["discrete"]["lift_count"]*math.pi*point["continuous"]["lift_diameter"]**2/4
            *ASSUMPTIONS["folded_cda_per_disk"])


def sizing(original, task):
    delta=task["installed"]["delta_kg"]
    if not task.get("cost_probe",{}).get("retain_mass",True):
        delta-=sum(task["installed"]["lift"].values())
    fixed=1115.+task["payload_kg"]+delta
    mass.require(original.__globals__["_FIXED_MASS"]==1156. and fixed>0,"Unexpected reference mass")
    native=FunctionType(original.__code__,dict(original.__globals__,_FIXED_MASS=fixed))
    def solve(wing):
        # Procedure.py interprets raw float angles as degrees. Feed exactly once in degrees.
        w=wing_model(task["candidate"]["continuous"])
        w.segments[0].dihedral_outboard=task["candidate"]["continuous"]["dihedral"]
        return native(w)
    def ledger(w):
        return dict(fixed_excluding_payload_kg=1115.,payload_kg=task["payload_kg"],
                    propulsion_delta_kg=delta,wing_kg=w,nominal_kg=1156.+w,
                    design_mass_kg=fixed+w,mission_kg=fixed+w)
    return solve,ledger


def expected(physical,task):
    fn,ledger=sizing(model.equations(physical),task)
    return {task["design"]:{task["mode"]:ledger(float(fn(None)))}}


class Problem(model.Problem):
    dispatch_cap_Wh = DISPATCH_WH

    def __init__(self,physical,work,case="B", *, revision=None):
        super().__init__(physical,work)
        from lsbo.space import DesignSpace
        mass.require(case in ("A","B"),"Case")
        mass.require(revision is None or (revision in (R2,R3) and case=="B"),"Unknown study revision")
        self.case, self.revision=case,revision
        self.space=self.problem.space=DesignSpace(variables(self.space,case,revision))
        self.problem.precheck=lambda point:layout(self.space.canonical(point).to_dict(),self.config["geometry"],revision)[2]
        self.schema_id=digest([self.schema_id,case,[v.__dict__ for v in self.space.variables],TC,ASSUMPTIONS])
        if revision:
            self.schema_id=digest([self.schema_id,revision,R2_ICA])
        self.contract_id=digest([self.contract_id,self.schema_id])

    def request(self,proposal,code,seed,arm,pos):
        point=proposal["candidate"]
        mass.require(self.canonical(point)==point,"Noncanonical design")
        check=self.precheck(point)
        mass.require(all(v<=0 for v in check.values()),"Static rejection")
        if self.revision in (R2,R3):
            # This screen belongs to sizing. The worker recomputes it in _size.
            # Keep the original aircraft constraint vector unchanged.
            check.pop("auxiliary_motor_size",None)
        candidate,p=project(point)
        ident=self.space.key(self.candidate_class(**point))
        key=f"{seed}/{arm}/{pos:03d}"
        return dict(task=f"{pos:03d}",design=ident,candidate_id=ident,key=key,source=key,code=code,
                    contract=self.contract_id,mode="arch_"+self.case,point=point,candidate=candidate,
                    payload_kg=p,precheck=check,config=self.config,installed=installed(point,self.config["geometry"],self.revision),
                    **({"study_revision":R3} if self.revision==R3 else {}),
                    **(({"dispatch_cap_Wh":self.dispatch_cap_Wh} if self.case=="B" else {"case_a_r9":True})
                       if getattr(self,"r9",False) else {}),
                    stations=stations(point))


def roster(p,seed,index):
    from ra_lsbo.x57_cold_sampling import _slots,_select
    rng=np.random.default_rng(seed)
    groups=[]
    for family in LAYOUTS:
        pts=[]
        for _ in range(24):
            ds,lo,step=_slots(p.space,family,rng)
            for d,u in zip(ds,lo+step*rng.random(lo.shape)):
                c=p.space.from_unit(u,d)
                if max(p.problem.precheck(c).values())<=0:
                    pts.append(c)
            if len(pts)>=24:
                break
        mass.require(len(pts)>=16,"Cannot fill screened roster "+family)
        groups.append(_select(p.space,pts))
    return [groups[(j+index)%3][j//3].to_dict() for j in range(8)]


def paired_roster(p, seed, index):
    """One matched random wing per seed plus five independently screened designs."""
    points=roster(p,seed,index)
    rng=np.random.default_rng(np.random.SeedSequence([seed, 1]))
    for _ in range(128):
        wing=p.space.sample(rng)
        # Central half-box only for shared continuous coordinates of this triad.
        common={v.name for v in p.space.continuous if "prop_layout" not in v.active_when}
        common.update(("tip_prop_rpm","tip_prop_diameter"))
        u=rng.uniform(.25,.75,len(p.space.continuous))
        if p.revision==R3:
            # Reserve one matched wing around the overlap of lift and energy.
            j=next(i for i,v in enumerate(p.space.continuous) if v.name=="wing_area")
            u[j]=(rng.uniform(10.75,11.75)-R2_AREA[0])/(R2_AREA[1]-R2_AREA[0])
        paired=[]
        for x in points[:3]:
            d=dict(x["discrete"])
            for k in ("wing_airfoil","has_winglet","blade_count"):
                d[k]=wing.discrete[k]
            vector=p.space.unit(p.candidate_class(**x))
            for j,v in enumerate(p.space.continuous):
                if v.name in common:
                    vector[j]=u[j]
            c=p.space.from_unit(vector,d)
            if max(p.problem.precheck(c).values())>0:
                break
            paired.append(c.to_dict())
        if len(paired)==3:
            result=paired+points[3:]
            if p.revision==R3:
                # Same payload in the matched triad and one upper-quartile
                # payload per layout in the independent triad. No label lookups.
                lo,hi=R3_PAYLOAD
                medium=rng.uniform(lo+.2*(hi-lo),lo+.5*(hi-lo))
                for j,x in enumerate(result[:6]):
                    x["continuous"]["payload_kg"]=medium if j<3 else rng.uniform(hi-.25*(hi-lo),hi)
            return result
    raise ValueError("No common statically admissible wing")
