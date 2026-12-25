import numpy as np

DISTANCE = 160934.4  # 100 statute miles
LIMIT = 47.0         # battery-terminal equivalent dispatchable budget
G = 9.80665
FAMILIES = ('Twin','Tip','DEP4','DEP6','DEP8')
STAGES = ('ground','climb1','climb2','cruise1','cruise2','cruise3','cruise4','cruise5','descent','approach')
# Inputs in physical units. d_ratio scales the reference propeller diameter
# for equal total disk area. span_fraction applies to distributed layouts only.
RANGES = dict(AR=(7.5,14.5), S=(10.2,17.8), taper=(.35,.9), tc=(.09,.16),
              twist=(-1.,4.), d_ratio=(.8,1.25), span_fraction=(.65,.95),
              flap_chord=(.15,.32), winglet_area=(.03,.12), shaft_kW=(100.,140.),
              V=(46.,76.), climb_setting=(.8,1.))
# Generic, idealized sections. No assignment to a named measured airfoil.
# clean CLmax and profile C_D, with different lift / drag compromises.
SECTIONS = np.array([[1.32,.0068],[1.40,.0075],[1.48,.0083],[1.56,.0092],[1.64,.0104]])
NVAR = len(RANGES)+3

