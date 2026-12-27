#Math imports
import numpy as np
import matplotlib.pyplot as plt

from isentropic_relations.functions import isentropic_eq

class SPIKE:
    '''
            ===================================================================================================
            Generate contour of a simple conical aerospike nozzle.
            Inputs:
                Pc          = Chamber pressure                                          [Pa]
                Pd          = Nozzle design exit pressure                               [Pa]
                Pa          = Ambient pressure                                          [Pa]
                thrust      = Thrust                                                    [N]
                theta       = Spike half-angle                                          [deg]

            Outputs:
                spike       = Numpy array of nozzle spike coordinates                   [-]
                cowl        = Numpy array of nozzle cowl coordinates                    [-]
            ===================================================================================================
    '''
    def __init__(self, phi=float, stoich=float, MR=float, mode=str, oxName=str, fuelName=str):
        self.phi = phi
        self.eq = isentropic_eq(phi=phi, stoich=stoich, MR=MR, mode=mode, oxName=oxName, fuelName=fuelName)

    def contour(self, Pc=float, Pd=float, Pa=float, thrust=float, theta=float):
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

        nu = np.deg2rad(theta)

        #Solve for ht quadratically
        a = -np.pi*np.cos(nu)
        b = 2*np.pi*Re
        c = -At

        ht = (-b + np.sqrt(b**2 - 4*a*c))/(2*a)

        Rs = Re - ht*np.cos(nu)
        Ls = Rs/np.tan(nu)

        spike = np.array([[0,0,Rs],[0,Ls, 0]])
        cowl = np.array([[0,ht*np.sin(nu), Rs + ht*np.cos(nu)]])

        return spike, cowl, Ls, Re, mdot

    def solve(self, Pc=float, Pd=float, Pa=float, thrust=float, theta=float, plot=False):
        spike_arr, cowl_arr, Ls, Re, mdot = self.contour(Pc=Pc, Pd=Pd, Pa=Pa, thrust=thrust, theta=theta)

        if plot:
            plt.plot(cowl_arr[:,1], cowl_arr[:,2], 'ro', label = 'Cowl')
            plt.plot(spike_arr[:,1], spike_arr[:,2], color = 'blue', label = 'Spike')

            plt.axis('equal'); plt.grid(); plt.legend(); plt.show()

        Isp = thrust/(9.81*mdot)

        return spike_arr, cowl_arr, Ls, Re, mdot, Isp
