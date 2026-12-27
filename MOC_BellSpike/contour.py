#Math imports
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt

from isentropic_relations.functions import isentropic_eq

class MOC_BELLSPIKE:
    def __init__(self, phi = float, stoich = float, MR = float, mode = str, oxName = str, fuelName = str):
        self.phi = phi
        self.eq = isentropic_eq(phi=phi, stoich = stoich, MR=MR, mode = mode, oxName=oxName, fuelName=fuelName)

    def contour(self, Pc = float, Pd = float, thrust = float, Rtc = float, Rts = float, Re = float, n = int, lambd = float):
        '''
        ===================================================================================================
        Generate contour of a flared aerospike nozzle using Method of Characteristics. 
        Inputs:
            Pc          = Chamber pressure                                          [Pa]
            Pd          = Nozzle design exit pressure                               [Pa]
            thrust      = Sea level thrust (Thrust Mode)                            [N]
            Rtc         = Radius of throat curvature on cowl                        [m]
            Rts         = Radius of throat curvature on spike                       [m]
            n           = # of characteristics                                      [-]
            lambd       = percentage of turning angle in spike                      [-]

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
        N = n**2                                                    #Number of nodes
        Pa = 101e3
        #Find mdot and throat area
        Me, er = self.eq.getEpsfromPePc(Pd, Pc, gamma)
        Rsp = 8.314 / (molar_m / 1000)
        Te = Tc / (1 + (gamma - 1)/2 * Me**2)
        ve = Me * np.sqrt(gamma * Rsp * Te)
        mdot = thrust / (ve + ((er*cstar)/Pc)*(Pd-Pa))
        #Find ht from mdot
        At = (mdot * cstar) / Pc
        k = Re - Rtc
        b = -2*k
        c = At/np.pi
        ht = (-b - np.sqrt(b**2 - 4*c))/2
        #Find total turning angle
        nu_d = self.eq.getNufromPeOvPc(Pe = Pd, Pc = Pc, gamma = gamma)
        nu_s = nu_d * lambd
        nu_c = nu_d * (1-lambd)

        #Initialize adjecent matrix and state vectors
        state = np.zeros((N, 9))    #[Row, x, y, theta, nu, K_p, K_n, m_p, m_n]
        c_in_index = np.zeros(n-1)
        s_in_index = np.zeros(n-1)
        c_out_index = np.zeros(n)
        s_out_index = np.zeros(n)
        Adj = np.zeros((N, N))
        #Find edge indeces that recieve char from throat
        d = 0
        for i in range(1, n):
            d += i
            c_in_index[i-1] = d
        d = 0
        for i in range(2, n+1):
            d += i
            s_in_index[i-2] = d
        #Find edge indeces that send char to wall
        c_out_index[0] = c_in_index[-1]
        s_out_index[0] = s_in_index[-1]
        d = c_in_index[-1]
        for i in range(1,n):
            d += n+1-i
            c_out_index[i] = d
        d = s_in_index[-1]
        for i in range(1,n):
            d += n-i
            s_out_index[i] = d
        #Initialize state vector rows
        node = 0
        for row in range(n):
            node += row
            state[node:node+row+1,0] = row
        node += row + 1
        for row in range(n, 2*n - 1):
            state[node:2*n-1-row + node,0] = int(row)
            node += 2*n - 1 - row
        #Define characteristic origins in adjecent matrix
        for node in range(int(n*(n+1)*0.5)):
            row = int(state[node,0])
            if node == 0:
                continue
            elif node in c_in_index:
                Adj[node-row,node] = 1
                continue
            elif node in s_in_index:
                Adj[node-row-1,node] = -1
                continue
            else:
                Adj[node-row,node] = 1
                Adj[node-row-1,node] = -1
        d = n
        row_log = [n]
        for node in range(int(n*(n+1)*0.5), N):
            row = int(state[node,0])
            if row not in row_log:
                row_log.append(row)
                d -= 1
            Adj[node-d,node] = -1
            Adj[node-d+1,node] = 1
        
        #Initialize contour coordinate matrices
        spike = np.zeros((2*n+1, 3))  #[x, y, m]
        cowl = np.zeros((2*n+1, 3))   #[x, y, m]
        spike[0,0:] = 0, Re - Rtc - ht, 0
        cowl[0,0:] = 0, Re - Rtc, 0

        #Initialize incremental angles and characterstics at throat radius
        char_s = np.zeros((n,4))    #[x, y, K+, m]
        char_c = np.zeros((n,4))    #[x, y, K-, m]
        alpha_s = np.linspace(0, nu_s, n+1)[1:]
        alpha_c = np.linspace(0, nu_c, n+1)[1:]
        for char in range(n):
            alpha_ns = alpha_s[char]
            mu_ns = self.eq.getMufromNu(alpha_ns, gamma)
            alpha_nc = alpha_c[char]
            mu_nc = self.eq.getMufromNu(alpha_nc, gamma)
            #Solve for coordinates and slope of char lines from spike      
            x_ns, y_ns, m_ns = Rts*np.sin(alpha_ns), Re - Rtc - ht - Rts*(1-np.cos(alpha_ns)), np.tan(mu_ns-alpha_ns)
            #Solve for coordinates and slope of char lines from cowl
            x_nc, y_nc, m_nc = Rtc*np.sin(alpha_nc), Re- Rtc*np.cos(alpha_nc), np.tan(alpha_nc-mu_nc)
            #Find K+ and K-
            Kp_n, Kn_n = -2*alpha_ns, 2*alpha_nc
            #Update arrays
            char_s[char,0:] = x_ns, y_ns, Kp_n, m_ns
            spike[char + 1,0:] = x_ns, y_ns, np.tan(-alpha_ns)
            char_c[char,0:] = x_nc, y_nc, Kn_n, m_nc 
            cowl[char + 1,0:] = x_nc, y_nc, np.tan(alpha_nc)

        ####===============================================================================================####
        ####1. SOLVE FOR NODES ============================================================================####
        ####===============================================================================================####
        neg_char_count = 1
        pos_char_count = 1

        for node in range(N):
            if node == 0:
                xp, yp, Kp_node, mp  = char_s[0,0:]
                xn, yn, Kn_node, mn  = char_c[0,0:]

            elif node in c_in_index:
                indexp = np.where(Adj[:,node] == 1)[0][0]
                xp, yp, Kp_node, mp = state[indexp,1], state[indexp,2], state[indexp,5], state[indexp,7]
                xn, yn, Kn_node, mn = char_c[neg_char_count,0:]
                neg_char_count += 1

            elif node in s_in_index:
                indexn = np.where(Adj[:,node] == -1)[0][0]
                xp, yp, Kp_node, mp = char_s[pos_char_count, 0:]
                xn, yn, Kn_node, mn = state[indexn,1], state[indexn,2], state[indexn,6], state[indexn,8]
                pos_char_count += 1

            else:
                indexp = np.where(Adj[:,node] == 1)[0][0]
                indexn = np.where(Adj[:,node] == -1)[0][0]
                xp, yp, Kp_node, mp = state[indexp,1], state[indexp,2], state[indexp,5], state[indexp,7]
                xn, yn, Kn_node, mn = state[indexn,1], state[indexn,2], state[indexn,6], state[indexn,8]
            
            eqn = np.array([[mp, -1],
                            [mn, -1]])
            b = np.array([mp*xp - yp, mn*xn - yn])
            x_node, y_node = np.linalg.solve(eqn, b)
            theta_node, nu_node = 0.5*(Kn_node + Kp_node), 0.5*(Kn_node - Kp_node)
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
        #Cowl generation
        for i in range(len(c_out_index)):
            indexp = int(c_out_index[i])
            x_node, y_node, theta_node, mp_node = state[indexp,1], state[indexp,2], state[indexp,3], state[indexp,7]
            x_cowl, y_cowl, m_cowl = cowl[n+i,:]
            eqn = np.array([[mp_node, -1],
                            [m_cowl, -1]])
            b = np.array([mp_node*x_node - y_node, m_cowl*x_cowl - y_cowl])
            x_new, y_new = np.linalg.solve(eqn, b)
            cowl[n+i+1,:] = x_new, y_new, np.tan(theta_node)

        #Spike generation
        for i in range(len(s_out_index)):
            indexn = int(s_out_index[i])
            x_node, y_node, theta_node, mn_node = state[indexn,1], state[indexn,2], state[indexn,3], state[indexn,8]
            x_spike, y_spike, m_spike = spike[n+i,:]
            eqn = np.array([[mn_node, -1],
                            [m_spike, -1]])
            b = np.array([mn_node*x_node - y_node, m_spike*x_spike - y_spike])
            x_new, y_new = np.linalg.solve(eqn, b)
            spike[n+i+1,:] = x_new, y_new, np.tan(theta_node)

        ####===============================================================================================####
        ####3. BUILD CHARACTERISTIC LINES =================================================================####
        ####===============================================================================================####
        chars = []

        # Throat chars into node 0
        chars.append([[char_s[0,0], char_s[0,1]], [state[0,1], state[0,2]]])
        chars.append([[char_c[0,0], char_c[0,1]], [state[0,1], state[0,2]]])

        # Throat chars into c_in and s_in nodes
        for k, nidx in enumerate(c_in_index):
            nidx = int(nidx)
            chars.append([[char_c[k+1,0], char_c[k+1,1]], [state[nidx,1], state[nidx,2]]])
        for k, nidx in enumerate(s_in_index):
            nidx = int(nidx)
            chars.append([[char_s[k+1,0], char_s[k+1,1]], [state[nidx,1], state[nidx,2]]])

        # Node-to-node connections from adjacency matrix
        rows, cols = np.where(Adj != 0)
        for i, j in zip(rows, cols):
            chars.append([[state[i,1], state[i,2]], [state[j,1], state[j,2]]])

        # Node-to-wall connections
        for i in range(len(c_out_index)):
            indexp = int(c_out_index[i])
            chars.append([[state[indexp,1], state[indexp,2]], [cowl[n+i+1,0], cowl[n+i+1,1]]])
        for i in range(len(s_out_index)):
            indexn = int(s_out_index[i])
            chars.append([[state[indexn,1], state[indexn,2]], [spike[n+i+1,0], spike[n+i+1,1]]])

        return state, spike, cowl, chars, At, er, mdot

    def solve(self, Pc = float, Pd = float, thrust = float, Rtc = float, Rts = float, n = int, lambd = float, plot = False):
        _, _, _, _, At, er, _ = self.contour(Pc=Pc, Pd=Pd, thrust=thrust, Rtc=Rtc, Rts=Rts, Re = 0.5, n=n, lambd=lambd)
        Re_max = np.sqrt((At*er)/np.pi)
        Re_min = Rtc + np.sqrt(At/np.pi) * 1.001

        def tip_residual(Re):
            _, spike, _, _, _, _, _ = self.contour(Pc=Pc, Pd=Pd, thrust=thrust, Rtc=Rtc, Rts=Rts, Re = Re, n=n, lambd=lambd)
            return spike[-1,1]

        #Re_max from the idealized area-ratio formula can undershoot once Rtc/Rts eat into
        #the area budget, so expand it until the bracket actually contains the root
        expand_iters = 0
        while tip_residual(Re_max) < 0:
            Re_max *= 1.5
            expand_iters += 1
            if expand_iters > 50:
                raise RuntimeError(
                    f"Could not bracket a valid Re root after expanding Re_max to {Re_max:.4g} "
                    f"(Pc={Pc}, Rtc={Rtc}, Rts={Rts}, lambd={lambd}) — geometry may be infeasible."
                )

        Re_sol = brentq(
            lambda Re: tip_residual(Re),
            Re_min,
            Re_max,
            xtol=1e-8
        )

        state, spike, cowl, chars, _, _, mdot = self.contour(Pc=Pc, Pd=Pd, thrust=thrust, Rtc=Rtc, Rts=Rts, Re = Re_sol, n=n, lambd=lambd)

        L = max(spike[:,0].max(), cowl[:,0].max())
        Isp = thrust/(9.81*mdot)

        if plot:
            plt.plot(spike[:,0], spike[:,1], 'b-', linewidth=1.5, label='Spike')
            plt.plot(cowl[:,0], cowl[:,1], 'r-', linewidth=1.5, label='Cowl')

            '''for line in chars:
                xs = [line[0][0], line[1][0]]
                ys = [line[0][1], line[1][1]]
                plt.plot(xs, ys, 'g-', linewidth=0.5, alpha=0.5)
'''
            plt.axhline(0, color='k')
            plt.axis('equal')
            plt.grid()
            plt.legend()
            plt.show()

        return spike, cowl, L, Re_sol, mdot, Isp