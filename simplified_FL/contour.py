#Math imports
import numpy as np
import matplotlib.pyplot as plt

from isentropic_relations.functions import isentropic_eq

class SIMPLIFIED_FL:
    '''
            ===================================================================================================
            Generate contour of a simplified flared aerospike nozzle.
            Inputs:
                Pc          = Chamber pressure                                          [Pa]
                Pd          = Nozzle design exit pressure                               [Pa]
                Pa          = Ambient pressure                                          [Pa]
                thrust      = Thrust                                                    [N]
                lambd       = spike/cowl turning-angle split ratio                      [-]
                psi         = cowl-to-spike length ratio                                [-]
                theta       = fixed total turning angle (only used if angle_mode='TH')  [rad]
                angle_mode  = 'PM' = use Prandtl-Meyer angle at Me, 'TH' = use theta     [-]

            Outputs:
                spike       = Numpy array of nozzle spike coordinates                   [-]
                cowl        = Numpy array of nozzle cowl coordinates                    [-]
            ===================================================================================================
    '''
    def __init__(self, phi=float, stoich=float, MR=float, mode=str, oxName=str, fuelName=str):
        self.phi = phi
        self.eq = isentropic_eq(phi=phi, stoich=stoich, MR=MR, mode=mode, oxName=oxName, fuelName=fuelName)

    def contour(self, Pc=float, Pd=float, Pa=float, thrust=float, lambd=float, psi=float, theta=float, angle_mode='PM'):
        #Properties
        cstar, Tc, molar_m, gamma = self.eq.getCEAProps(Pc=Pc)

        #Find Me, eps (brentq-bounded to the supersonic root)
        Me, eps = self.eq.getEpsfromPePc(Pd, Pc, gamma)

        #Find mdot
        Te = Tc * self.eq.getTeOvTc(Me, gamma)
        ve = self.eq.MtoV(Me, Te, molar_m, gamma)
        mdot = thrust / (ve + ((eps*cstar)/Pc)*(Pd-Pa))

        #Find At, Ae, Re
        At = (mdot*cstar)/Pc
        Ae = eps*At
        Re = np.sqrt(Ae/np.pi)

        #Find total turning angle
        if angle_mode == 'TH':
            nu = theta
        else:
            nu = self.eq.getNu(Me, gamma)

        #Find theta_s, theta_c
        theta_s = nu/(lambd+1)
        theta_c = nu - theta_s

        if abs(theta_c) < 1e-10:
            # Flat cowl (lambd=0): cowl has no angle, Rs from throat area constraint
            Rs = np.sqrt(Re**2 - At/np.pi)
            Rc = 0.0
            Ra = Re
            Ls = Rs/np.tan(theta_s)
            Lc = Ls * psi
        else:
            #Find Rs, Rc
            k = np.tan(theta_s)/(psi*np.tan(theta_c))
            a = 1 - k**2
            b = -2*Re
            c = Re**2 - (At/np.pi)

            if abs(a) < 1e-10:
                Rc = (Re**2 - At/np.pi)/(2*Re)
            else:
                Rc = (-b - np.sqrt(b**2 - 4*a*c))/(2*a)

            Rs = k*Rc
            Ra = Re - Rc
            Lc = Rc/np.tan(theta_c)
            Ls = Rs/np.tan(theta_s)

        cowl = np.array([[0,0,Ra],[0,Lc,Re]])  * 1000
        spike = np.array([[0,0,Rs],[0,Ls,0]])  * 1000

        return spike, cowl, Lc, Ls, Re, mdot

    def solve(self, Pc=float, Pd=float, Pa=float, thrust=float, lambd=float, psi=float, theta=float, angle_mode='PM', plot=False):
        spike_arr, cowl_arr, Lc, Ls, Re, mdot = self.contour(
            Pc=Pc, Pd=Pd, Pa=Pa, thrust=thrust, lambd=lambd, psi=psi, theta=theta, angle_mode=angle_mode
        )
        Isp = thrust/(9.81*mdot)
        L = max(Lc, Ls)

        if plot:
            plt.plot(cowl_arr[:,1], cowl_arr[:,2], color = 'red')
            plt.plot(spike_arr[:,1], spike_arr[:,2], color = 'blue')

            plt.axis('equal')
            plt.show()

        return spike_arr, cowl_arr, L, Re, mdot, Isp

    def getnu(self, Me, gamma):
        return self.eq.getNu(Me, gamma)
