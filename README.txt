AEROSPIKE NOZZLE TOOL
=====================

Contour-generation and performance-sizing tools for several nozzle types
(simple conical aerospike, bell, flared bell-spike, internal-external
aerospike, truncated flared aerospike), all built on a shared
isentropic-flow/CEA propellant layer.


LAYOUT
------

  Aerospike Nozzle Tool/
    isentropic_relations/   Shared CEA + isentropic-flow math (isentropic_eq)
    spike/                  Simple conical aerospike              (SPIKE)
    MOC_Bell/                Bell nozzle, Method of Characteristics       (MOC_BELL_2D)
    MOC_BellSpike/           Flared bell-spike aerospike, MOC              (MOC_BELLSPIKE)
    MOC_IE/                  Internal-external aerospike, MOC              (MOC_IE)
    MOC_FL/                  Truncated flared aerospike, MOC                (MOC_FL)
    simplified_FL/           Simplified (non-MOC) flared aerospike        (SIMPLIFIED_FL)
    example.ipynb            Usage examples for every class above

Each nozzle folder is a plain Python package (__init__.py re-exports its
one class), so they're importable from the top level as
"from spike import SPIKE", etc. All of them import isentropic_relations
as a sibling package, so anything in this tree needs to be run with the
project root on sys.path -- either through example.ipynb (whose working
directory is the root) or via "python -m <folder>.contour" from the
root, not by running a contour.py file directly.


REQUIREMENTS
------------

numpy, scipy, matplotlib, rocketcea (wraps NASA CEA for combustion
properties).


SHARED PROPELLANT LAYER -- isentropic_relations.isentropic_eq
---------------------------------------------------------------

Every nozzle class wraps one of these. It owns the rocketcea CEA_Obj and
all of the isentropic-flow relations the nozzle classes call into.

  isentropic_eq(phi=1.2, stoich=1.0, MR=1.0, mode='ER',
                oxName='LOX', fuelName='RP1')

Constructor inputs:

  phi                Equivalence ratio                                [-]
  stoich              Stoichiometric O/F mass ratio for the chosen
                      propellant pair -- used to convert phi into an
                      O/F ratio when mode='ER'. Several common
                      LOX/fuel pairs have a built-in value that
                      overrides whatever you pass; only pairs not in
                      that table actually use your stoich.            [-]
  MR                  O/F mass ratio, used directly when mode='MR'    [-]
  mode                'ER' = derive O/F from phi/stoich
                      'MR' = use MR directly                          [-]
  oxName, fuelName    RocketCEA propellant names (e.g. 'LOX', 'RP1')  [-]

Key methods (all nozzle classes call these instead of touching CEA or
fsolve directly):

  getCEAProps(Pc)
      -> cstar, Tc, molar_m, gamma
      Chamber properties at chamber pressure Pc.

  getEpsfromPePc(Pe, Pc, gamma)
      -> Me, eps
      Exit Mach number and area ratio for a target Pe/Pc. Root-found
      with brentq bounded to M>1, so it always lands on the physical
      supersonic branch (unlike a plain fsolve, which can converge to
      the unphysical -M root since the pressure relation is even in M).

  getTeOvTc(M, g)        -> Te/Tc   Static/chamber temperature ratio
  getPeOvPc(M, g)        -> Pe/Pc   Static/chamber pressure ratio
  getEps(M, g)           -> A/A* at Mach M
  MtoV(M, T, molar_m, g) -> velocity [m/s], Mach number converted to
                            velocity at temperature T
  CF_isentropic(Mi, Pa, Pc, g) -> thrust coefficient
  getNu(M, g)            -> Prandtl-Meyer angle [rad]
  getMachfromNu(nu, g)   -> Mach number (inverse of getNu, via brentq)
  getNufromPeOvPc(Pe, Pc, g) -> Prandtl-Meyer angle [rad] for a given
                                 pressure ratio
  getMufromNu(nu, g)     -> Mach angle [rad]


COMMON CLASS PATTERN
---------------------

Every nozzle class follows the same shape:

  nozzle = <CLASS>(phi=..., stoich=..., MR=..., mode=...,
                    oxName=..., fuelName=...)   # propellant setup, once
  result = nozzle.solve(Pc=..., Pd=..., ..., plot=True)
                                                 # geometry + performance,
                                                 # per design point

  __init__     Takes only the propellant definition (passed straight
               through to an internal isentropic_eq, stored as
               self.eq) -- it does no CEA calls itself.

  contour(...) Takes the actual design-point inputs (Pc, Pd, thrust,
               geometry parameters) and returns the raw spike/cowl
               coordinate arrays plus intermediate results (At, mdot,
               etc.). This is what solve() calls, and what any of the
               MOC classes' root-finders (below) call repeatedly.

  solve(...)   Calls contour(...) once (for the direct-form classes)
               or wraps a brentq search over contour(...) to size the
               exit radius Re such that the spike contour actually
               closes (for the MOC-based classes -- see below), then
               optionally plots and returns the final geometry +
               performance numbers, always ending in Isp.


SPIKE -- class SPIKE
----------------------

Simplest model: a straight conical spike at a fixed half-angle, sized
from a 1D mass-flow/area-ratio balance (no Method of Characteristics --
this is the fast, low-fidelity option).

  s = SPIKE(phi=1.2, stoich=3.48, MR=1.0, mode='ER',
            oxName='LOX', fuelName='RP1')
  spike_arr, cowl_arr, Ls, Re, mdot, Isp = \
      s.solve(Pc, Pd, Pa, thrust, theta, plot=True)

solve() inputs:
  Pc        Chamber pressure                    [Pa]
  Pd        Design (nozzle) exit pressure        [Pa]
  Pa        Ambient pressure                     [Pa]
  thrust    Target thrust                        [N]
  theta     Spike half-angle                     [deg]

Outputs:
  spike_arr, cowl_arr   [x, y]-style point arrays (2 points each:
                        throat/base and tip) for the spike and cowl lip
  Ls        Spike length                         [m]
  Re        Cowl (throat lip) radius              [m]
  mdot      Total propellant mass flow            [kg/s]
  Isp       Specific impulse (thrust / (9.81*mdot))  [s]


MOC_BELL -- class MOC_BELL_2D
--------------------------------

Classic 2D bell (not aerospike) nozzle contour, built point-by-point
with the Method of Characteristics from the throat out to the design
exit condition.

  b = MOC_BELL_2D(phi=..., stoich=..., MR=..., mode=...,
                   oxName=..., fuelName=...)
  nozzle_arr, L, Re, mdot, Isp = b.solve(Pc, Pd, Pa, thrust, Rt, n, plot=True)

solve() inputs:
  Rt    Throat radius of curvature                [m]
  n     Number of characteristic lines used to build the mesh
        (more = smoother contour, slower)          [-]

L = nozzle axial length, Re = exit radius, nozzle_arr = [x, y, slope]
wall contour points. Pc, Pd, Pa, thrust, mdot, Isp as above.


MOC_BELLSPIKE -- class MOC_BELLSPIKE
---------------------------------------

Flared (curved) bell-spike aerospike: both the spike and the cowl are
curved MOC contours, sharing the total expansion angle between them.

  bs = MOC_BELLSPIKE(phi=..., stoich=..., MR=..., mode=...,
                      oxName=..., fuelName=...)
  spike_arr, cowl_arr, L, Re_sol, mdot, Isp = \
      bs.solve(Pc, Pd, thrust, Rtc, Rts, n, lambd, plot=True)

solve() inputs:
  Rtc     Throat radius of curvature, cowl side    [m]
  Rts     Throat radius of curvature, spike side   [m]
  n       Characteristics per side (mesh density)  [-]
  lambd   Fraction of total turning angle assigned to the spike side
          (1-lambd goes to the cowl)                [-]

solve() internally searches over the cowl radius Re with brentq
(expanding its bracket automatically if the closed-form starting guess
undershoots) until the spike contour's tip actually closes onto the
centerline (spike[-1,1] == 0); Re_sol is that solved radius, Pa is
fixed internally at 101 kPa, and L is the overall axial extent.


MOC_IE -- class MOC_IE
-------------------------

Internal-external (plug-cluster style) aerospike: flow turns partly on
an internal wall before expanding externally over the spike.

  ie = MOC_IE(phi=..., stoich=..., MR=..., mode=...,
              oxName=..., fuelName=...)
  spike_arr, cowl_arr, L, Re_sol, mdot, Isp = \
      ie.solve(Pc, Pd, thrust, Rt, n1, n2, lambd, plot=True)

solve() inputs:
  Rt      Throat radius of curvature               [m]
  n1      Characteristics in the internal region     [-]
  n2      Characteristics in the external region     [-]
  lambd   Fraction of total turning angle taken internally  [-]

Same brentq-on-Re pattern as MOC_BellSpike to close the spike contour.
Pa fixed internally at 101.3 kPa.


MOC_FL -- class MOC_FL
-------------------------

Truncated flared aerospike: builds a full bell-type internal expansion,
truncates it, then continues the external expansion (with a centerline
reflection region) out to the design pressure -- the most detailed /
highest-fidelity model here.

  fl = MOC_FL(phi=..., stoich=..., MR=..., mode=...,
              oxName=..., fuelName=...)
  spike_arr, cowl_arr, L, Re_sol, mdot, Isp = \
      fl.solve(Pc, Pd, thrust, Rt, n_int, n_ext, lambd, plot=True)

solve() inputs:
  Rt       Throat radius of curvature                       [m]
  n_int    Characteristics in the internal (bell) mesh        [-]
  n_ext    Characteristics in each external mesh region       [-]
  lambd    Truncation ratio of the internal (bell) section    [-]

Re is again solved via a self-expanding brentq bracket so the spike tip
actually closes; Pa fixed internally at 101 kPa.


SIMPLIFIED_FL -- class SIMPLIFIED_FL
---------------------------------------

Simplified (closed-form, non-MOC) flared aerospike: spike and cowl are
each a single straight/conical segment rather than a full
characteristics mesh -- a fast approximation to MOC_BellSpike/MOC_FL.

  sf = SIMPLIFIED_FL(phi=..., stoich=..., MR=..., mode=...,
                      oxName=..., fuelName=...)
  spike_arr, cowl_arr, L, Re, mdot, Isp = \
      sf.solve(Pc, Pd, Pa, thrust, lambd, psi, theta,
               angle_mode='PM', plot=True)

solve() inputs:
  lambd        Spike/cowl turning-angle split ratio           [-]
  psi          Cowl-to-spike length ratio                     [-]
  theta        Fixed total turning angle -- only used when
               angle_mode='TH'                                [rad]
  angle_mode   'PM' = derive turning angle from the Prandtl-Meyer
               angle at Me
               'TH' = use theta directly                      [-]

L = max(Lc, Ls) (cowl length vs. spike length, whichever is larger).


VARIABLE GLOSSARY
------------------

  Pc                  Chamber pressure                             [Pa]
  Pd / Pe             Design (nozzle) exit pressure                [Pa]
  Pa                  Ambient pressure                             [Pa]
  thrust              Target thrust                                [N]
  phi                 Equivalence ratio                            [-]
  stoich              Stoichiometric O/F mass ratio                [-]
  MR                  O/F mass ratio                               [-]
  mode                'ER'/'MR' -- how the O/F ratio is specified  [-]
  oxName, fuelName    RocketCEA propellant names                   [-]
  cstar               Characteristic velocity                      [m/s]
  Tc                  Chamber (stagnation) temperature              [K]
  molar_m / MW        Combustion product molar mass                [g/mol]
  gamma               Ratio of specific heats                      [-]
  Rsp                 Specific gas constant
                       (8.314 / (molar_m/1000))                    [J/(kg*K)]
  Me                  Exit Mach number                             [-]
  eps / er            Area ratio Ae/At                             [-]
  At, Ae              Throat / exit area                           [m^2]
  Re                  Exit (cowl lip) radius                       [m]
  Rt, Rtc, Rts        Throat radius of curvature
                       (single / cowl-side / spike-side)           [m]
  ht                  Throat gap height (annular throat thickness) [m]
  Rs, Rc              Spike-side / cowl-side radius at a station   [m]
  Ls, Lc              Spike / cowl length                          [m]
  nu, nu_d            Total flow-turning (Prandtl-Meyer) angle      [rad]
  lambd               Turning-angle split or truncation ratio
                       (meaning is class-specific -- see each
                       section above)                               [-]
  psi                 Cowl-to-spike length ratio
                       (simplified_FL only)                        [-]
  n, n1, n2,
  n_int, n_ext        Number of characteristic lines
                       (MOC mesh density)                          [-]
  mdot                Total propellant mass flow                  [kg/s]
  Isp                 Specific impulse, thrust/(9.81*mdot)         [s]
  L                   Overall nozzle axial length                  [m]
