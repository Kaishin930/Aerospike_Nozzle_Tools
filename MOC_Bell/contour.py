#System imports
'''import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))'''
#Math imports
import numpy as np
import matplotlib.pyplot as plt

from isentropic_relations.functions import isentropic_eq

class MOC_BELL_2D:
    '''
            ===================================================================================================
            Generate contour of a flared bell nozzle using Method of Characteristics. 
            Inputs:
                Pc          = Chamber pressure                                          [Pa]
                Pd          = Nozzle design exit pressure                               [Pa]
                thrust_sl   = Sea level thrust (Thrust Mode)                            [N]
                Rt          = Radius of throat curvature                                [m]
                n           = # of characteristics                                      [-]
    
            Outputs:
                spike       = Numpy array of nozzle spike coordinates                   [-]
                cowl        = Numpy array of nozzle cowl coordinates                    [-]
            ===================================================================================================
    '''
    def __init__(self, phi=float, stoich=float, MR=float, mode=str, oxName=str, fuelName=str):
        self.phi = phi
        self.eq = isentropic_eq(phi=phi, stoich=stoich, MR=MR, mode=mode, oxName=oxName, fuelName=fuelName)

    def contour(self, Pc=float, Pd=float, Pa=float, thrust=float, Rt=float, n=int):
        cstar, Tc, molar_m, gamma = self.eq.getCEAProps(Pc=Pc)
        N = int(n*(n+1)/2)
        Me, er = self.eq.getEpsfromPePc(Pd, Pc, gamma)
        Rsp = 8.314 / (molar_m / 1000)
        Te = Tc / (1 + (gamma - 1)/2 * Me**2)
        ve = Me * np.sqrt(gamma * Rsp * Te)
        mdot = thrust / (ve + ((er*cstar)/Pc)*(Pd-Pa))
        At = (mdot * cstar) / Pc
        ht = np.sqrt(At/np.pi)
        nu_d = self.eq.getNufromPeOvPc(Pe=Pd, Pc=Pc, gamma=gamma)
        nu_w = nu_d/2

        state = np.zeros((N, 9))
        center_nodes_index = np.zeros(n)
        out_index = np.zeros(n)
        Adj = np.zeros((N, N))
        d = 0; e = n-1
        for i in range(n):
            center_nodes_index[i] = d
            out_index[i] = e
            d += n-i; e += n-i-1
        d = 0
        for i in range(n):
            state[d:d+n-i, 0] = n-i-1
            d += n-i
        for i in range(1, N):
            row = int(state[i, 0])
            if row == n-1:
                Adj[i-1, i] = 1
            elif i in center_nodes_index:
                Adj[i-row-1, i] = -1
            else:
                Adj[i-row-1, i] = -1
                Adj[i-1, i] = 1

        nozzle = np.zeros((2*n+1, 3))
        nozzle[0, :] = 0, ht, 0
        chars = np.zeros((n, 4))
        alpha = np.linspace(0, nu_w, n+1)[1:]
        for char in range(n):
            alpha_t = alpha[char]
            mu_t = self.eq.getMufromNu(alpha_t, gamma)
            x_t = Rt*np.sin(alpha_t); y_t = ht + Rt - Rt*np.cos(alpha_t)
            chars[char, :] = x_t, y_t, 2*alpha_t, np.tan(alpha_t - mu_t)
            nozzle[char+1, :] = x_t, y_t, np.tan(alpha_t)

        for node in range(N):
            if node in center_nodes_index:
                y_node = 0; theta_node = 0
                if node == 0:
                    xn, yn, Kn, mn = chars[0, :]
                else:
                    indexn = np.where(Adj[:, node] == -1)[0][0]
                    xn, yn, Kn, mn = state[indexn,1], state[indexn,2], state[indexn,6], state[indexn,8]
                Kn_node = Kn                # 2D: Kn conserved, no correction
                nu_node = Kn_node
                Kp_node = -nu_node
                x_node  = xn - (yn / mn)
            else:
                row = int(state[node, 0])
                indexp = np.where(Adj[:, node] == 1)[0][0]
                xp, yp, Kp, mp = state[indexp,1], state[indexp,2], state[indexp,5], state[indexp,7]
                if row == n-1:
                    xn, yn, Kn, mn = chars[node, :]
                else:
                    indexn = np.where(Adj[:, node] == -1)[0][0]
                    xn, yn, Kn, mn = state[indexn,1], state[indexn,2], state[indexn,6], state[indexn,8]
                eqn = np.array([[mp, -1], [mn, -1]])
                b   = np.array([mp*xp - yp, mn*xn - yn])
                x_node, y_node = np.linalg.solve(eqn, b)
                Kp_node = Kp; Kn_node = Kn  # 2D: K values conserved exactly
                theta_node = 0.5*(Kn_node + Kp_node)
                nu_node    = 0.5*(Kn_node - Kp_node)

            mu_node = self.eq.getMufromNu(nu_node, gamma)
            state[node, 1:] = x_node, y_node, theta_node, nu_node, Kp_node, Kn_node, \
                               np.tan(theta_node+mu_node), np.tan(theta_node-mu_node)

        for i in range(len(out_index)):
            indexp = int(out_index[i])
            x_n, y_n, theta_n, mp_n = state[indexp,1], state[indexp,2], state[indexp,3], state[indexp,7]
            xw, yw, mw = nozzle[n+i, :]
            theta_avg = 0.5*(theta_n + np.arctan(mw))
            m_wall = np.tan(theta_avg)
            eqn = np.array([[mp_n, -1], [m_wall, -1]])
            b   = np.array([mp_n*x_n - y_n, m_wall*xw - yw])
            x_new, y_new = np.linalg.solve(eqn, b)
            nozzle[n+i+1, :] = x_new, y_new, np.tan(theta_avg)

        return state, nozzle, mdot

    def solve(self, Pc=float, Pd=float, Pa=float, thrust=float, Rt=float, n=int, plot=False):
        state, nozzle_arr, mdot = self.contour(Pc=Pc, Pd=Pd, Pa=Pa, thrust=thrust, Rt=Rt, n=n)
        Re = nozzle_arr[-1, 1]
        L = nozzle_arr[-1, 2]
        Isp = thrust/(9.81*mdot)

        if plot:
            plt.plot(nozzle_arr[:,0]*1e3, nozzle_arr[:,1]*1e3, 'r-', linewidth=1.5, label='Wall (2D)')
            #plt.scatter(state[:,1]*1e3, state[:,2]*1e3, s=10, c='g', zorder=5, label='Nodes (2D)')
            plt.axhline(0, color='k', linewidth=0.8)
            plt.xlabel('x [mm]'); plt.ylabel('y [mm]')
            plt.axis('equal'); plt.grid(); plt.legend(); plt.show()
        return nozzle_arr, L, Re, mdot, Isp

'''class MOC_BELL_solver:
    def __init__(self, phi = float, stoich = float, MR = float, mode = str, oxName = str, fuelName = str):
        self.phi = phi
        self.eq = isentropic_eq(phi=phi, stoich s= stoich, MR = MR, mode = mode, oxName=oxName, fuelName=fuelName)

    def contour(self, Pc = float, Pd = float, Pa = float, thrust = float, Rt = float, n = int):
        
        ===================================================================================================
        Generate contour of a flared bell nozzle using Method of Characteristics. 
        Inputs:
            Pc          = Chamber pressure                                          [Pa]
            Pd          = Nozzle design exit pressure                               [Pa]
            thrust_sl   = Sea level thrust (Thrust Mode)                            [N]
            Rt          = Radius of throat curvature                                [m]
            n           = # of characteristics                                      [-]

        Outputs:
            spike       = Numpy array of nozzle spike coordinates                   [-]
            cowl        = Numpy array of nozzle cowl coordinates                    [-]
        ===================================================================================================  
        
        ####===============================================================================================####
        ####0. INITIALIZATION =============================================================================####
        ####===============================================================================================####
        #Properties
        cstar, Tc, molar_m, gamma = self.eq.getCEAProps(Pc=Pc)
        N = int(n*(n+1)/2)                                               #Number of nodes
        #Find mdot and throat area
        Me, er = self.eq.getEpsfromPePc(Pd, Pc, gamma)
        Rsp = 8.314 / (molar_m / 1000)
        Te = Tc / (1 + (gamma - 1)/2 * Me**2)
        ve = Me * np.sqrt(gamma * Rsp * Te)
        mdot = thrust / (ve + ((er*cstar)/Pc)*(Pd-Pa))
        #Find ht from mdot
        At = (mdot * cstar) / Pc
        ht = np.sqrt(At/np.pi)
        #Find total turning angle
        nu_d = self.eq.getNufromPeOvPc(Pe = Pd, Pc = Pc, gamma = gamma)
        nu_w = nu_d/2

        #Initialize adjecent matrix and state vectors
        state = np.zeros((N, 9))    #[Row, x, y, theta, nu, K_p, K_n, m_p, m_n]
        center_nodes_index = np.zeros(n)
        out_index = np.zeros(n)
        Adj = np.zeros((N, N))
        #Find Center nodes and characteristic origins for nozzle wall
        d = 0
        e = n-1
        for i in range(n):
            center_nodes_index[i] = d
            out_index[i] = e
            d += n-i
            e += n-i-1
        #Find edge indeces that recieve char from throat
        d = 0
        for i in range(n):
            state[d:d+n-i,0] = n-i-1
            d += n-i
        #Initialize Adjecent matrix
        for i in range(1,N):
            row = int(state[i,0])
            if row == n-1:
                Adj[i-1,i] = 1
            elif i in center_nodes_index:
                Adj[i-row-1,i] = -1
            else:
                Adj[i-row-1,i] = -1
                Adj[i-1,i] = 1

        #Initialize contour coordinate matrix
        nozzle = np.zeros((2*n+1, 3))  #[x, y, m]
        nozzle[0,:] = 0, ht, 0

        #Initialize incremental angles and characterstics at throat radius
        chars = np.zeros((n,5))    #[x, y, alpha, K-, m]
        alpha = np.linspace(0, nu_w, n+1)[1:]
        for char in range(n):
            alpha_t = alpha[char]
            mu_t = self.eq.getMufromNu(alpha_t, gamma)
            #Solve for coordinates and slope of char lines from throat
            x_t, y_t, m_t = Rt*np.sin(alpha_t), ht + Rt - Rt*np.cos(alpha_t), np.tan(alpha_t-mu_t)
            #Find K-
            Kn_t = 2*alpha_t
            #Update array
            chars[char,:] = x_t, y_t, alpha_t, Kn_t, m_t
            nozzle[char+1,:] = x_t, y_t, np.tan(alpha_t)
            
        ####===============================================================================================####
        ####1. SOLVE FOR NODES ============================================================================####
        ####===============================================================================================####
        for node in range(N):
            print(f'Current Node: {node}')
            if node in center_nodes_index:
                y_node = 0
                theta_node = 0
                if node == 0:
                    xn, yn, thetan, Kn, mn = chars[0,:]
                else:
                    indexn = np.where(Adj[:,node] == -1)[0][0]
                    xn, yn, Kn, thetan, mn = state[indexn,1], state[indexn,2], state[indexn,6], state[indexn,3], state[indexn,8]
                Kn_node = Kn       # axis limit: dKn = theta_n
                nu_node = Kn_node
                Kp_node = -nu_node
                x_node = xn - (yn/mn)
            else:
                row = int(state[node, 0])
                indexp = np.where(Adj[:,node] == 1)[0][0]
                xp, yp, thetap, nup, Kp, mp = state[indexp,1], state[indexp,2], state[indexp,3], state[indexp,4], state[indexp,5], state[indexp,7]
                Mp = self.eq.getMachfromNu(nup, gamma)
                if row == n-1:
                    xn, yn, thetan, Kn, mn = chars[node, :]
                    nun = thetan
                else:
                    indexn = np.where(Adj[:,node] == -1)[0][0]
                    xn, yn, thetan, nun, Kn, mn = state[indexn,1], state[indexn,2], state[indexn,3], state[indexn,4], state[indexn,6], state[indexn,8]
                Mn = self.eq.getMachfromNu(nun, gamma)
                
                #First guesses
                eqn = np.array([[mp, -1], 
                                [mn, -1]])
                b   = np.array([mp*xp - yp, mn*xn - yn])
                x_node, y_node = np.linalg.solve(eqn, b)
                theta_node     = 0.5*(Kn + Kp); nu_node    = 0.5*(Kn - Kp)
                
                #Trapizoidal Euler solvers
                def dKp_trap(nu_node, theta_node, y_node):
                    M_node = self.eq.getMachfromNu(nu_node, gamma)
                    y_avg  = 0.5*(y_node + yp)
                    
                    def Fp(M, theta):
                        if abs(theta) < 1e-6:
                            return 0
                        else:
                            return -np.sin(theta)/(np.sqrt(M**2-1)*np.sin(theta) + np.cos(theta))
                        
                    return 0.5*(Fp(M_node, theta_node) + Fp(Mp, thetap)) * np.log(y_node/yp)
                
                def dKn_trap(nu_node, theta_node, y_node):
                    M_node = self.eq.getMachfromNu(nu_node, gamma)
                    y_avg  = 0.5*(y_node + yn)

                    def Fn(M, theta):
                        if abs(theta) < 1e-6:
                            return 0
                        else: 
                            return np.sin(theta)/(np.sqrt(M**2-1)*np.sin(theta) - np.cos(theta))

                    return 0.5*(Fn(M_node, theta_node) + Fn(Mn, thetan)) * np.log(y_node/yn)
                
                #Solve until convergence
                res = 1
                theta_old = theta_node; nu_old = nu_node
                x_old = x_node; y_old = y_node
                omega = 0.1
                while res > 1e-6:                    
                    dKp = dKp_trap(nu_old, theta_old, y_old)
                    dKn = dKn_trap(nu_old, theta_old, y_old)
                    
                    Kp_raw    = Kp + dKp; Kn_raw = Kn + dKn
                    theta_raw = 0.5*(Kn_raw + Kp_raw)
                    nu_raw    = 0.5*(Kn_raw - Kp_raw)
                    mu_raw    = self.eq.getMufromNu(nu_raw, gamma)

                    mp_raw, mn_raw = np.tan(theta_raw+mu_raw), np.tan(theta_raw-mu_raw)
                    mp_avg = 0.5*(mp + mp_raw)
                    mn_avg = 0.5*(mn + mn_raw)

                    eqn = np.array([[mp_avg, -1],
                                    [mn_avg, -1]])
                    b = np.array([mp_avg*xp - yp, mn_avg*xn - yn])
                    x_raw , y_raw = np.linalg.solve(eqn, b)
                    
                    theta_node = theta_old + omega*(theta_raw - theta_old)
                    nu_node    = nu_old    + omega*(nu_raw    - nu_old)
                    x_node     = x_old     + omega*(x_raw     - x_old)
                    y_node     = y_old     + omega*(y_raw     - y_old)
                    mu_node    = self.eq.getMufromNu(nu_node, gamma)
                    
                    res = max(
                        abs(theta_node - theta_old),
                        abs(nu_node - nu_old),
                        abs(x_node - x_old),
                        abs(y_node - y_old)
                    )

                    Kn_node = theta_node + nu_node
                    Kp_node = theta_node - nu_node
                    
                    theta_old = theta_node
                    nu_old    = nu_node
                    x_old     = x_node
                    y_old     = y_node
                    
            mu_node = self.eq.getMufromNu(nu_node, gamma)
            mp_node, mn_node = np.tan(theta_node+mu_node), np.tan(theta_node-mu_node)
            
            state[node,1] = x_node
            state[node,2] = y_node
            state[node,3] = theta_node
            state[node,4] = nu_node
            state[node,5] = Kp_node
            state[node,6] = Kn_node
            state[node,7] = mp_node
            state[node,8] = mn_node

        ####===============================================================================================####
        ####2. SOLVE CONTOUR ==============================================================================####
        ####===============================================================================================####
        #Nozzle generation
        for i in range(len(out_index)):
            indexp = int(out_index[i])
            x_node, y_node, theta_node, mp_node = state[indexp,1], state[indexp,2], state[indexp,3], state[indexp,7]
            x_nozzle, y_nozzle, m_nozzle = nozzle[n+i,:]
            theta_avg = 0.5*(theta_node + np.arctan(m_nozzle))
            m_wall = np.tan(theta_avg)
            eqn = np.array([[mp_node, -1],
                            [m_wall, -1]])
            b = np.array([mp_node*x_node - y_node, m_wall*x_nozzle - y_nozzle])
            x_new, y_new = np.linalg.solve(eqn, b)
            nozzle[n+i+1,:] = x_new, y_new, np.tan(theta_avg)

        return state, nozzle, At, er, mdot

    def solve(self, Pc = float, Pd = float, Pa = float, thrust = float, Rt = float, n = int, plot = False):
        state, nozzle, At, er_design, mdot = self.contour(Pc=Pc, Pd=Pd, Pa = Pa, thrust=thrust, Rt=Rt, n=n)
        Re = nozzle[-1, 1]
        ht = np.sqrt(At / np.pi)
        er_geom = (Re / ht) ** 2
        print(f"--- Axi MOC Area Ratio Check ---")
        print(f"  Design (isentropic):  {er_design:.4f}")
        print(f"  Geometric (Re/ht)^2:  {er_geom:.4f}  | error: {abs(er_geom - er_design)/er_design*100:.3f}%")

        if plot:
            plt.plot(nozzle[:,0], nozzle[:,1], 'r-', linewidth=1.5, label='Wall (axi)')
            plt.scatter(state[:,1], state[:,2], s=10, c='r', zorder=5, label='Nodes (axi)')
            plt.axhline(0, color='k', linewidth=0.8)
            plt.xlabel('x [mm]')
            plt.ylabel('y [mm]')
            plt.axis('equal')
            plt.grid()
            plt.legend()
            plt.show()

        return state, nozzle, mdot, Re'''