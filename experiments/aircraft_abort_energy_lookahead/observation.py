"""Prefix energy from the registered constant-power flight phases."""
import numpy as np

from ra_lsbo.partial_bo.problems import actuator_disk_power


def phase_schedule(problem, candidate):
    settings = problem.settings
    scenario = settings['scenario']
    wing = candidate['continuous']
    parallel = candidate['discrete']['parallel_strings']
    count, diameter, _, _ = problem.geometry(candidate)
    area, aspect = wing['wing_area'], wing['aspect_ratio']
    pack_delta = (128*parallel - 5120) * settings['cell_mass_kg'] / settings['pack_cell_mass_fraction']
    fixed_mass = settings['fixed_mass_kg'] + pack_delta + scenario['payload_delta_kg']
    mass = fixed_mass + settings['wing_areal_density_kg_m2']*area + 2*count + 4*count*(diameter/1.5)**3
    weight = mass*9.80665
    rho, airspeed, climb = settings['rho_kg_m3'], wing['cruise_airspeed'], settings['climb_height_m']
    cruise_distance = settings['nominal_cruise_distance_m'] * airspeed / (airspeed - scenario['headwind_m_s'])
    phases = [(40., 2., climb/2.), (airspeed, 0., cruise_distance/airspeed),
              (40., -1.5, climb/1.5), (40., 0., settings['reserve_duration_s'])]
    power = []
    for speed, climb_rate, _ in phases:
        lift = weight/(.5*rho*speed**2*area)
        cd = settings['profile_cd'] + lift**2/(np.pi*settings['oswald_e']*aspect)
        drag = .5*rho*speed**2*area*cd
        thrust = max(0., drag + weight*climb_rate/speed)
        disk_area = count*np.pi*(diameter/2)**2
        power.append(actuator_disk_power(thrust, speed, rho, disk_area)/settings['electric_efficiency'] + 500.)
    return np.array([phase[2] for phase in phases]), np.array(power)


def energy_at_elapsed(durations, power, elapsed):
    starts = np.r_[0., durations.cumsum()[:-1]]
    spent = np.clip(np.asarray(elapsed)[..., None] - starts, 0., durations)
    return spent @ power / 3600.


def fantasy_bounds(problem, candidate, edges):
    """One supported integration endpoint per positive timing cell."""
    durations, power = phase_schedule(problem, candidate)
    steps = np.maximum(1, np.ceil(durations/problem.settings['integration_step_s']).astype(int))
    elapsed = np.repeat(durations/steps, steps).cumsum()
    boundaries = np.r_[edges, 1.]
    midpoints = (boundaries[1:] + boundaries[:-1])/2.
    desired = durations.sum()*(1. - midpoints)
    grid = np.abs(elapsed[:, None] - desired).argmin(axis=0)
    # The first and last endpoints absorb the Gaussian tails outside the timing grid.
    return energy_at_elapsed(durations, power, elapsed[grid])
