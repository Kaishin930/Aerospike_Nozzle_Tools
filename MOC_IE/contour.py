#Math imports
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt

from isentropic_relations.functions import isentropic_eq

class MOC_IE:
    def __init__(self, phi = float, stoich = float, MR = float, mode = str, oxName = str, fuelName = str):
        self.phi = phi
        self.eq = isentropic_eq(phi=phi, stoich = stoich, MR=MR, mode = mode, oxName=oxName, fuelName=fuelName)

    def contour(self, Pc = float, Pd = float, thrust = float, Rt = float, Re = float, n1 = int, n2 = int, lambd = float):
        '''
        ===================================================================================================
        Generate contour of a internal-external aerospike nozzle using Method of Characteristics. 
        Inputs:
            Pc          = Chamber pressure                                          [Pa]
            Pd          = Nozzle design exit pressure                               [Pa]
            thrust      = Sea level thrust (Thrust Mode)                            [N]
            Rt          = Radius of throat curvature                                [m]
            Re          = Radius of nozzle                                          [m]
            n1          = # of characteristics in internal section                  [-]
            n2          = # of characteristics in external section                  [-]
            lambd       = percentage of turning angle in internal section           [-]

        Outputs:
            spike       = Numpy array of nozzle spike coordinates                   [-]
            cowl        = Numpy array of nozzle cowl coordinates                    [-]
        ===================================================================================================    
        '''
        ####===============================================================================================####
        ####0. INITIALIZATION =============================================================================####
        ####===============================================================================================####
        #Properties
        cstar, Tc, molar_m, gamma = self.eq.getCEAProps(Pc=Pc)
        Pa = 101.3e3
        nu_d = self.eq.getNufromPeOvPc(Pe = Pd, Pc = Pc, gamma = gamma)
        nu_i = nu_d * lambd
        nu_e = nu_d * (1-lambd)
        delta = nu_d - 2*nu_i
        
        #Find mdot to achieve thrust at sea level
        Me, er = self.eq.getEpsfromPePc(Pd, Pc, gamma)
        Rsp = 8.314 / (molar_m / 1000)
        Te = Tc / (1 + (gamma - 1)/2 * Me**2)
        ve = Me * np.sqrt(gamma * Rsp * Te)
        mdot = thrust / (ve + ((er*cstar)/Pc)*(Pd-Pa))
        
        #Find Geometric parameters
        At = (mdot * cstar) / Pc
        
        #Solve for ht quadratically
        a = -np.pi*np.cos(delta)
        b = 2*np.pi*Re
        c = -At
        ht = (-b + np.sqrt(b**2 - 4*a*c))/(2*a)
        Rs = Re - ht*np.cos(delta)
        
        #Initialize arrays
        nu_d = self.eq.getNufromPeOvPc(Pe = Pd, Pc = Pc, gamma = gamma)
        spike = np.zeros((n1 + n2, 3))                      #[x, y, theta]
        spike[0,0], spike[0,1], spike[0,2] = 0, Rs, -delta
        cowl = np.zeros((n1, 3))                            #[x, y, theta]
        cowl[0,0], cowl[0,1], cowl[0,2]= ht*np.sin(delta), Rs + ht*np.cos(delta), -delta
        alpha_i = np.linspace(0, nu_i, n1)
        alpha_e = np.linspace(0, nu_e, n2+1)[1:]
        nu_e_array = np.linspace(nu_i, nu_d, n2+1)[1:]
        
        ####===============================================================================================####
        ####1. INTERNAL REGION ============================================================================####
        ####===============================================================================================####
        for n in range(1,n1):
            alpha_n = alpha_i[n]
            #Geometric parameters
            xs, ys = Rt*np.sin(alpha_n+delta) - Rt*np.sin(delta), Rs - Rt*np.cos(delta) + Rt*np.cos(delta + alpha_n)
            xc, yc = cowl[n-1,0], cowl[n-1,1]
            #Angles
            mu_n = self.eq.getMufromNu(nu = alpha_n, g = gamma)
            theta_s, theta_c = -(alpha_n+delta), cowl[n-1,2]
            ms, mc = np.tan(mu_n + theta_s), np.tan(theta_c)
            #Sytem of equation between char line and previous cowl
            eqn = np.array([[ms, -1],
                            [mc, -1]])
            b = np.array([ms*xs-ys, mc*xc-yc])
            xnew, ynew = np.linalg.solve(eqn, b)
            #Update points in array
            cowl[n,0] = xnew
            cowl[n,1] = ynew
            cowl[n,2] = theta_s
            spike[n,0] = xs
            spike[n,1] = ys
            spike[n,2] = theta_s
    
        ####===============================================================================================####
        ####2. EXTERNAL REGION ============================================================================####
        ####===============================================================================================####
        #Find lip conditions
        xl, yl, theta_l = cowl[-1,0], cowl[-1,1], cowl[-1,2]

        for n in range(n1, n1 + n2):
            alpha_n = alpha_e[n-n1]
            nu_n = nu_e_array[n-n1]
            #Geometric Parameters
            xs, ys, theta_s = spike[n-1,0], spike[n-1,1], spike[n-1,2]
            #Angles
            theta_new = theta_l + alpha_n
            mu_n = self.eq.getMufromNu(nu = nu_n, g = gamma)
            mn = np.tan(theta_l + alpha_n - mu_n)
            ms = np.tan(theta_s)
            #System of equation between char line and previous spike point
            eqn = np.array([[ms, -1],
                            [mn, -1]])
            b = np.array([ms*xs - ys, mn*xl - yl])
            xnew, ynew = np.linalg.solve(eqn, b)
            #Update arrays
            spike[n,0] = xnew
            spike[n,1] = ynew
            spike[n,2] = theta_new

        ####===============================================================================================####
                
        # Build characteristic lines: each is [[x1,y1],[x2,y2]]
        chars = []
        # Internal: spike[n] -> cowl[n]
        for n in range(1, n1):
            chars.append([[spike[n,0], spike[n,1]], [cowl[n,0], cowl[n,1]]])
        # External: cowl lip -> spike[n]
        xl_adj, yl_adj = cowl[-1,0], cowl[-1,1]
        for n in range(n1, n1 + n2):
            chars.append([[xl_adj, yl_adj], [spike[n,0], spike[n,1]]])

        return spike, cowl, chars, At, mdot

    def solve(self,Pc = float, Pd = float, thrust = float, Rt = float, n1 = int, n2 = int, lambd = float, plot = False):
        _, _, _, At, _ = self.contour(Pc=Pc,
                                            Pd=Pd,
                                            thrust=thrust,
                                            Re=0.5,
                                            Rt=Rt,
                                            n1=n1,
                                            n2=n2,
                                            lambd=lambd
                                            )   
        
        def tip_residual(Re):
            spike, _, _, _, _= self.contour(
                Pc=Pc,
                Pd=Pd,
                thrust=thrust,
                Re=Re,
                Rt=Rt,
                n1=n1,
                n2=n2,
                lambd=lambd
            )

            return spike[-1, 1]

        Re_min = np.sqrt(At/np.pi) * 1.001

        Re_sol = brentq(
            lambda Re: tip_residual(Re), 
            Re_min,
            0.5,
            xtol=1e-8
        )

        spike, cowl, chars, At, mdot = self.contour(Pc = Pc, Pd = Pd, thrust = thrust, Rt = Rt, Re = Re_sol, n1 = n1, n2 = n2, lambd = lambd)
        L = spike[-1,0]
        Isp = thrust/(9.81*mdot)
        if plot:
            plt.plot(spike[:,0], spike[:,1], 'b-', label = 'Spike')
            plt.plot(cowl[:,0], cowl[:,1], 'r-', label = 'Cowl')

            '''for line in chars:
                xs = [line[0][0], line[1][0]]
                ys = [line[0][1], line[1][1]]
                plt.plot(xs, ys, 'g-', linewidth=0.5, alpha=0.5)'''

            plt.axhline(0, color = 'k')

            plt.axis('equal')
            plt.legend()
            plt.grid()
            plt.show()

        return spike, cowl, L, Re_sol, mdot, Isp