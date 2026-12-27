#Math imports
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt

from isentropic_relations.functions import isentropic_eq

class MOC_FL:
    def __init__(self, phi = float, stoich = float, MR = float, mode = str, oxName = str, fuelName = str):
            self.phi = phi
            self.eq = isentropic_eq(phi=phi, stoich = stoich, MR=MR, mode = mode, oxName=oxName, fuelName=fuelName)

    def contour(self, Pc = float, Pd = float, thrust = float, Rt = float, Re = float, n_int = int, n_ext = int, lambd = float):
        '''
        ===================================================================================================
        Generate contour of a truncated flared aerospike nozzle using Method of Characteristics.
        Inputs:
            Pc          = Chamber pressure                                          [Pa]
            Pd          = Nozzle design exit pressure                               [Pa]
            thrust   = Sea level thrust (Thrust Mode)                            [N]
            Rt          = Radius of throat curvature                                [m]
            n_int       = # of internal characteristics                             [-]
            n_ext       = # of external characteristics                             [-]
            lambd       = Truncation ratio for internal section                     [-]

        Outputs:
            spike       = Numpy array of nozzle spike coordinates                   [-]
            cowl        = Numpy array of nozzle cowl coordinates                    [-]
        ===================================================================================================
        '''
        ####===============================================================================================####
        ####0. INITIALIZATION =============================================================================####
        ####===============================================================================================####
        
        #Properties----------------------------------------------------------------------------------------
        cstar, Tc, molar_m, gamma = self.eq.getCEAProps(Pc=Pc)
        Pa = 101e3
        #Find mdot and throat area
        Me, er = self.eq.getEpsfromPePc(Pd, Pc, gamma)
        Rsp = 8314 / molar_m
        Te = Tc / (1 + (gamma - 1)/2 * Me**2)
        ve = Me * np.sqrt(gamma * Rsp * Te)
        mdot = thrust / (ve + ((er*cstar)/Pc)*(Pd-Pa))
        #Find ht from mdot
        At = (mdot * cstar) / Pc
        k = Re - Rt
        b = -2*k
        c = At/np.pi
        ht = (-b - np.sqrt(b**2 - 4*c))/2
        #Find total turning angle
        nu_d = self.eq.getNufromPeOvPc(Pe = Pd, Pc = Pc, gamma = gamma)/2

        #Matrices Initialization---------------------------------------------------------------------------
        n_bell = round(n_int*lambd)                 #Number of characteristics that build the internal section
        n_out = n_int - n_bell                      #Number of characteristics that 'spill' from the internal section
        N_bell = n_int**2                           #Number of nodes that build the bell mesh
        N_ext = n_out*n_ext                         #Number of nodes that build the external expansion 1/expansion 2 region characteristic mesh
        N_ref = int(n_out*(n_out+1)*0.5)            #Number of nodes that build the reflection characteristc mesh

        spike = np.zeros((n_int+n_bell+n_ext+1,3))    #[x,y,m] Coordinate matrix of spike
        spike[0,:] = 0, Re - Rt - ht, 0
        cowl = np.zeros((n_int+n_bell+1,3))           #[x,y,m] Coordinate matrix of cowl
        cowl[0,0:] = 0, Re - Rt, 0

        #Initialize Bell Section Matrices-----------------------------------------------------------------
        state_bell = np.zeros((N_bell, 8))    #[x, y, theta, nu, K_p, K_n, m_p, m_n]
        Adj_bell = np.zeros((N_bell, N_bell))

        #Bell mesh in/out index
        bellc_in_index = np.linspace(0,n_int-1,n_int)
        bells_in_index = np.linspace(0,n_int*(n_int-1),n_int)
        bellc_out_index = np.linspace(n_int-1,N_bell-1,n_int)
        bells_out_index = np.linspace(n_int*(n_int-1),N_bell-1,n_int)

        #Bell adjecent matrix initialization
        for node in range(N_bell):
            if node == 0:
                continue
            elif node in bellc_in_index:
                Adj_bell[node-1,node] = 1
                continue
            elif node in bells_in_index:
                Adj_bell[node-n_int,node] = -1
                continue
            Adj_bell[node-1,node] = 1
            Adj_bell[node-n_int,node] = -1

        #Initialize External Section Matrices--------------------------------------------------------------
        #Both external 1/externa 2 sections have identical in/out indeces and adjecent matrix
        state_ext1 = np.zeros((N_ext, 8)) #[x, y, theta, nu, K_p, K_n, m_p, m_n]
        state_ext2 = np.zeros((N_ext, 8)) #[x, y, theta, nu, K_p, K_n, m_p, m_n]
        Adj_ext  = np.zeros((N_ext, N_ext))

        #External section 1 in/out index
        extc_in_index = np.linspace(0,n_ext-1,n_ext)
        exts_in_index = np.linspace(0,n_ext*(n_out-1),n_out)
        exts_out_index = np.linspace(n_ext*(n_out-1),n_ext*n_out-1,n_ext)
        Adj_ext = np.zeros((N_ext, N_ext))

        #External section 1 adjecent matrix initialization
        for node in range(N_ext):
            if node == 0:
                continue
            elif node in extc_in_index:
                Adj_ext[node-1,node] = 1
                continue
            elif node in exts_in_index:
                Adj_ext[node-n_ext,node] = -1
                continue
            Adj_ext[node-1,node] = 1
            Adj_ext[node-n_ext,node] = -1

        #Initialize Reflection Section Matrices------------------------------------------------------------
        state_ref = np.zeros((N_ref,8)) #[x, y, theta, nu, K_p, K_n, m_p, m_n]
        Adj_ref = np.zeros((N_ref, N_ref))

        #Reflection section in/out/wall index
        ref_in_index = np.linspace(0,n_out-1,n_out)
        ref_out_index = np.zeros(n_out)
        ref_wall_index = np.zeros(n_out)

        d = n_out-1
        for i in range(n_out):
            ref_out_index[i] = d
            d += n_out - i - 1

        d = 0
        for i in range(n_out):
            ref_wall_index[i] = d
            d += n_out - i

        #Reflection section adjecent matrix initialization
        d = n_out
        for node in range(N_ref):
            if node == 0:
                continue
            elif node in ref_in_index:
                Adj_ref[node-1,node] = 1
                if node in ref_out_index:
                    d -= 1
                continue
            elif node in ref_wall_index:
                Adj_ref[node-d,node] = -1
                continue
            elif node in ref_out_index:
                Adj_ref[node-1,node] = 1
                Adj_ref[node-d,node] = -1
                d -= 1
                continue
            Adj_ref[node-1,node] = 1
            Adj_ref[node-d,node] = -1

        #Initialize incremental angles and characterstics at throat radius---------------------------------
        char_s = np.zeros((n_int,4))    #[x, y, K+, m]
        char_c = np.zeros((n_int,4))    #[x, y, K-, m]
        alpha_s = np.linspace(0, nu_d, n_int+1)[1:]
        alpha_c = np.linspace(0, nu_d, n_int+1)[1:]

        for char in range(n_int):
            alpha_ns = alpha_s[char]
            mu_ns = self.eq.getMufromNu(alpha_ns, gamma)
            alpha_nc = alpha_c[char]
            mu_nc = self.eq.getMufromNu(alpha_nc, gamma)

            #Solve for coordinates and slope of char lines from spike
            x_ns, y_ns, m_ns = Rt*np.sin(alpha_ns), Re - Rt - ht - Rt*(1-np.cos(alpha_ns)), np.tan(mu_ns-alpha_ns)

            #Solve for coordinates and slope of char lines from cowl
            x_nc, y_nc, m_nc = Rt*np.sin(alpha_nc), Re- Rt*np.cos(alpha_nc), np.tan(alpha_nc-mu_nc)

            #Find K+ and K-
            Kp_n, Kn_n = -2*alpha_ns, 2*alpha_nc

            #Update arrays
            char_s[char,0:] = x_ns, y_ns, Kp_n, m_ns
            spike[char + 1,0:] = x_ns, y_ns, np.tan(-alpha_ns)
            char_c[char,0:] = x_nc, y_nc, Kn_n, m_nc
            cowl[char + 1,0:] = x_nc, y_nc, np.tan(alpha_nc)

        nu_bell = alpha_s[n_bell-1]
        nu_tip = nu_d - nu_bell

        ####===============================================================================================####
        ####1. BELL SECTION ===============================================================================####
        ####===============================================================================================####
        #Mesh Generation
        neg_char_count = 1
        pos_char_count = 1
        chars_bell = []    #Characteristic line segments -- captures every
                            #edge as it's actually used (throat->bell and
                            #intra-bell alike), not just intra-region ones.

        for node in range(N_bell):
            if node == 0:
                xp, yp, Kp_node, mp  = char_s[0,0:]
                xn, yn, Kn_node, mn  = char_c[0,0:]

            elif node in bellc_in_index:
                indexp = np.where(Adj_bell[:,node] == 1)[0][0]
                xp, yp, Kp_node, mp = state_bell[indexp,0], state_bell[indexp,1], state_bell[indexp,4], state_bell[indexp,6]
                xn, yn, Kn_node, mn = char_c[neg_char_count,0:]
                neg_char_count += 1

            elif node in bells_in_index:
                indexn = np.where(Adj_bell[:,node] == -1)[0][0]
                xp, yp, Kp_node, mp = char_s[pos_char_count, 0:]
                xn, yn, Kn_node, mn = state_bell[indexn,0], state_bell[indexn,1], state_bell[indexn,5], state_bell[indexn,7]
                pos_char_count += 1

            else:
                indexp = np.where(Adj_bell[:,node] == 1)[0][0]
                indexn = np.where(Adj_bell[:,node] == -1)[0][0]
                xp, yp, Kp_node, mp = state_bell[indexp,0], state_bell[indexp,1], state_bell[indexp,4], state_bell[indexp,6]
                xn, yn, Kn_node, mn = state_bell[indexn,0], state_bell[indexn,1], state_bell[indexn,5], state_bell[indexn,7]
            
            eqn = np.array([[mp, -1],
                            [mn, -1]])
            b = np.array([mp*xp - yp, mn*xn - yn])
            x_node, y_node = np.linalg.solve(eqn, b)
            chars_bell.append([[xp, yp], [x_node, y_node]])
            chars_bell.append([[xn, yn], [x_node, y_node]])
            theta_node, nu_node = 0.5*(Kn_node + Kp_node), 0.5*(Kn_node - Kp_node)
            mu_node = self.eq.getMufromNu(nu_node, gamma)
            mp_node, mn_node = np.tan(theta_node+mu_node), np.tan(theta_node-mu_node)

            state_bell[node,0] = x_node
            state_bell[node,1] = y_node
            state_bell[node,2] = theta_node
            state_bell[node,3] = nu_node
            state_bell[node,4] = Kp_node
            state_bell[node,5] = Kn_node
            state_bell[node,6] = mp_node
            state_bell[node,7] = mn_node

        #Cowl generation
        for i in range(n_bell):
            indexp = int(bellc_out_index[i])
            x_node, y_node, theta_node, mp_node = state_bell[indexp,0], state_bell[indexp,1], state_bell[indexp,2], state_bell[indexp,6]
            x_cowl, y_cowl, m_cowl = cowl[n_int+i,:]
            eqn = np.array([[mp_node, -1],
                            [m_cowl, -1]])
            b = np.array([mp_node*x_node - y_node, m_cowl*x_cowl - y_cowl])
            x_new, y_new = np.linalg.solve(eqn, b)
            cowl[n_int+i+1,:] = x_new, y_new, np.tan(theta_node)

        #Spike generation
        for i in range(n_bell):
            indexn = int(bells_out_index[i])
            x_node, y_node, theta_node, mn_node = state_bell[indexn,0], state_bell[indexn,1], state_bell[indexn,2], state_bell[indexn,7]
            x_spike, y_spike, m_spike = spike[n_int+i,:]
            eqn = np.array([[mn_node, -1],
                            [m_spike, -1]])
            b = np.array([mn_node*x_node - y_node, m_spike*x_spike - y_spike])
            x_new, y_new = np.linalg.solve(eqn, b)
            spike[n_int+i+1,:] = x_new, y_new, np.tan(theta_node)

        ####===============================================================================================####
        ####2. EXTERNAL SECTION 1 =========================================================================####
        ####===============================================================================================####
        
        #Initialize incremental angles and characterstics at cowl tip--------------------------------------
        char_tip = np.zeros((n_ext,4))                          #[x, y, K-, m]
        char_tip[:,0], char_tip[:,1] = cowl[-1,0], cowl[-1,1]
        theta_tip = np.arctan(cowl[-1,2])
        alpha_tip = np.linspace(0, nu_tip, n_ext)

        for char in range(n_ext):
            alpha_n = alpha_tip[char]
            mu_n = self.eq.getMufromNu(nu_bell+alpha_n, gamma)
            m_n = np.tan(theta_tip + alpha_n - mu_n)
            Kn_n = theta_tip+alpha_n + nu_bell+alpha_n

            char_tip[char,2] = Kn_n
            char_tip[char,3] = m_n

        #Mesh Generation
        pos_char_count = 1
        neg_char_count = 1
        chars_ext1 = []

        for node in range(N_ext):
            if node == 0:
                indexp = int(bellc_out_index[n_bell])
                xp, yp, Kp_node, mp = state_bell[indexp,0], state_bell[indexp,1], state_bell[indexp,4], state_bell[indexp,6]
                xn, yn, Kn_node, mn = char_tip[0,:]

            elif node in extc_in_index:
                indexp = np.where(Adj_ext[:,node] == 1)[0][0]
                xp, yp, Kp_node, mp = state_ext1[indexp,0], state_ext1[indexp,1], state_ext1[indexp,4], state_ext1[indexp,6]
                xn, yn, Kn_node, mn = char_tip[neg_char_count,:]
                neg_char_count += 1

            elif node in exts_in_index:
                indexp = int(bellc_out_index[n_bell+pos_char_count])
                indexn = np.where(Adj_ext[:,node] == -1)[0][0]
                xp, yp, Kp_node, mp = state_bell[indexp,0], state_bell[indexp,1], state_bell[indexp,4], state_bell[indexp,6]
                xn, yn, Kn_node, mn = state_ext1[indexn,0], state_ext1[indexn,1], state_ext1[indexn,5], state_ext1[indexn,7]
                pos_char_count += 1

            else:
                indexp = np.where(Adj_ext[:,node] == 1)[0][0]
                indexn = np.where(Adj_ext[:,node] == -1)[0][0]
                xp, yp, Kp_node, mp = state_ext1[indexp,0], state_ext1[indexp,1], state_ext1[indexp,4], state_ext1[indexp,6]
                xn, yn, Kn_node, mn = state_ext1[indexn,0], state_ext1[indexn,1], state_ext1[indexn,5], state_ext1[indexn,7]

            eqn = np.array([[mp, -1],
                            [mn, -1]])
            b = np.array([mp*xp - yp, mn*xn - yn])
            x_node, y_node = np.linalg.solve(eqn, b)
            chars_ext1.append([[xp, yp], [x_node, y_node]])
            chars_ext1.append([[xn, yn], [x_node, y_node]])
            theta_node, nu_node = 0.5*(Kn_node + Kp_node), 0.5*(Kn_node - Kp_node)
            mu_node = self.eq.getMufromNu(nu_node, gamma)
            mp_node, mn_node = np.tan(theta_node+mu_node), np.tan(theta_node-mu_node)

            state_ext1[node,0] = x_node
            state_ext1[node,1] = y_node
            state_ext1[node,2] = theta_node
            state_ext1[node,3] = nu_node
            state_ext1[node,4] = Kp_node
            state_ext1[node,5] = Kn_node
            state_ext1[node,6] = mp_node
            state_ext1[node,7] = mn_node

        ####===============================================================================================####
        ####3. REFLECTION SECTION =========================================================================####
        ####===============================================================================================####

        #Mesh Generation
        x_str, y_str, m_str = spike[n_int+n_bell,:]
        theta_str = np.arctan(m_str)

        neg_char_count = 1
        chars_ref = []

        for node in range(N_ref):
            if node in ref_wall_index:
                if node == 0:
                    indexn = int(bells_out_index[n_bell])
                    xn, yn, Kn_node, mn = state_bell[indexn,0], state_bell[indexn,1], state_bell[indexn,5], state_bell[indexn,7]
                else:
                    indexn = np.where(Adj_ref[:,node] == -1)[0][0]
                    xn, yn, Kn_node, mn = state_ref[indexn,0], state_ref[indexn,1], state_ref[indexn,5], state_ref[indexn,7]

                eqn = np.array([[m_str, -1],
                                [mn, -1]])
                b = np.array([m_str*x_str - y_str, mn*xn - yn])
                x_node, y_node = np.linalg.solve(eqn, b)
                chars_ref.append([[x_str, y_str], [x_node, y_node]])
                chars_ref.append([[xn, yn], [x_node, y_node]])
                theta_node, nu_node = theta_str, Kn_node - theta_str
                mu_node = self.eq.getMufromNu(nu_node, gamma)
                mp_node, mn_node = np.tan(theta_node+mu_node), np.tan(theta_node-mu_node)
                Kp_node = theta_node - nu_node

                state_ref[node,0] = x_node
                state_ref[node,1] = y_node
                state_ref[node,2] = theta_node
                state_ref[node,3] = nu_node
                state_ref[node,4] = Kp_node
                state_ref[node,5] = Kn_node
                state_ref[node,6] = mp_node
                state_ref[node,7] = mn_node

            else:
                if node in ref_in_index:
                    indexp = np.where(Adj_ref[:,node] == 1)[0][0]
                    indexn = int(bells_out_index[n_bell + neg_char_count])
                    xp, yp, Kp_node, mp = state_ref[indexp,0], state_ref[indexp,1], state_ref[indexp,4], state_ref[indexp,6]
                    xn, yn, Kn_node, mn = state_bell[indexn,0], state_bell[indexn,1], state_bell[indexn,5], state_bell[indexn,7]
                    neg_char_count += 1
                else:
                    indexp = np.where(Adj_ref[:,node] == 1)[0][0]
                    indexn = np.where(Adj_ref[:,node] == -1)[0][0]
                    xp, yp, Kp_node, mp = state_ref[indexp,0], state_ref[indexp,1], state_ref[indexp,4], state_ref[indexp,6]
                    xn, yn, Kn_node, mn = state_ref[indexn,0], state_ref[indexn,1], state_ref[indexn,5], state_ref[indexn,7]

                eqn = np.array([[mp, -1],
                                [mn, -1]])
                b = np.array([mp*xp - yp, mn*xn - yn])
                x_node, y_node = np.linalg.solve(eqn, b)
                chars_ref.append([[xp, yp], [x_node, y_node]])
                chars_ref.append([[xn, yn], [x_node, y_node]])
                theta_node, nu_node = 0.5*(Kn_node + Kp_node), 0.5*(Kn_node - Kp_node)
                mu_node = self.eq.getMufromNu(nu_node, gamma)
                mp_node, mn_node = np.tan(theta_node+mu_node), np.tan(theta_node-mu_node)

                state_ref[node,0] = x_node
                state_ref[node,1] = y_node
                state_ref[node,2] = theta_node
                state_ref[node,3] = nu_node
                state_ref[node,4] = Kp_node
                state_ref[node,5] = Kn_node
                state_ref[node,6] = mp_node
                state_ref[node,7] = mn_node

        ####===============================================================================================####
        ####4. EXTERNAL REGION 2 ==========================================================================####
        ####===============================================================================================####

        #Mesh Generation
        pos_char_count = 1
        neg_char_count = 1
        chars_ext2 = []

        for node in range(N_ext):
            if node == 0:
                indexp = int(ref_out_index[0])
                indexn = int(exts_out_index[0])
                xp, yp, Kp_node, mp = state_ref[indexp,0], state_ref[indexp,1], state_ref[indexp,4], state_ref[indexp,6]
                xn, yn, Kn_node, mn = state_ext1[indexn,0], state_ext1[indexn,1], state_ext1[indexn,5], state_ext1[indexn,7]

            elif node in extc_in_index:
                indexp = np.where(Adj_ext[:,node] == 1)[0][0]
                indexn = int(exts_out_index[neg_char_count])
                xp, yp, Kp_node, mp = state_ext2[indexp,0], state_ext2[indexp,1], state_ext2[indexp,4], state_ext2[indexp,6]
                xn, yn, Kn_node, mn = state_ext1[indexn,0], state_ext1[indexn,1], state_ext1[indexn,5], state_ext1[indexn,7]
                neg_char_count += 1

            elif node in exts_in_index:
                indexp = int(ref_out_index[pos_char_count])
                indexn = np.where(Adj_ext[:,node] == -1)[0][0]
                xp, yp, Kp_node, mp = state_ref[indexp,0], state_ref[indexp,1], state_ref[indexp,4], state_ref[indexp,6]
                xn, yn, Kn_node, mn = state_ext2[indexn,0], state_ext2[indexn,1], state_ext2[indexn,5], state_ext2[indexn,7]
                pos_char_count += 1

            else:
                indexp = np.where(Adj_ext[:,node] == 1)[0][0]
                indexn = np.where(Adj_ext[:,node] == -1)[0][0]
                xp, yp, Kp_node, mp = state_ext2[indexp,0], state_ext2[indexp,1], state_ext2[indexp,4], state_ext2[indexp,6]
                xn, yn, Kn_node, mn = state_ext2[indexn,0], state_ext2[indexn,1], state_ext2[indexn,5], state_ext2[indexn,7]

            eqn = np.array([[mp, -1],
                            [mn, -1]])
            b = np.array([mp*xp - yp, mn*xn - yn])
            x_node, y_node = np.linalg.solve(eqn, b)
            chars_ext2.append([[xp, yp], [x_node, y_node]])
            chars_ext2.append([[xn, yn], [x_node, y_node]])
            theta_node, nu_node = 0.5*(Kn_node + Kp_node), 0.5*(Kn_node - Kp_node)
            mu_node = self.eq.getMufromNu(nu_node, gamma)
            mp_node, mn_node = np.tan(theta_node+mu_node), np.tan(theta_node-mu_node)

            state_ext2[node,0] = x_node
            state_ext2[node,1] = y_node
            state_ext2[node,2] = theta_node
            state_ext2[node,3] = nu_node
            state_ext2[node,4] = Kp_node
            state_ext2[node,5] = Kn_node
            state_ext2[node,6] = mp_node
            state_ext2[node,7] = mn_node

        #Generate spike
        for i in range(n_ext):
            indexn = int(exts_out_index[i])
            x_node, y_node, theta_node, mn_node = state_ext2[indexn,0], state_ext2[indexn,1], state_ext2[indexn,2], state_ext2[indexn,7]
            x_spike, y_spike, m_spike = spike[n_int+n_bell+i,:]
            eqn = np.array([[mn_node, -1],
                            [m_spike, -1]])
            b = np.array([mn_node*x_node - y_node, m_spike*x_spike - y_spike])
            x_new, y_new = np.linalg.solve(eqn, b)
            spike[n_int+n_bell+i+1,:] = x_new, y_new, np.tan(theta_node)

        #chars_bell/chars_ext1/chars_ref/chars_ext2 were built inline, as
        #each node was actually computed -- this captures every edge that
        #was really used (throat->bell, bell->external-1, bell->reflection,
        #reflection/external-1->external-2, and every intra-region edge),
        #not just the intra-region subset an Adj-matrix pass would give.
        return spike, cowl, At, er, mdot, state_bell, state_ext1, state_ref, state_ext2, chars_bell, chars_ext1, chars_ref, chars_ext2
        
    def solve(self, Pc = float, Pd = float, thrust = float, Rt = float, n_int = int, n_ext = int, lambd = float, plot = False):
        _, _, At, er, _, _, _, _, _, _, _, _, _ = self.contour(
            Pc=Pc, Pd=Pd, thrust=thrust, Rt=Rt, Re=0.5, n_int=n_int, n_ext=n_ext, lambd=lambd
        )
        Re_max = np.sqrt((At*er)/np.pi)
        Re_min = Rt + np.sqrt(At/np.pi) * 1.001

        def tip_residual(Re):
            spike, _, _, _, _, _, _, _, _, _, _, _, _ = self.contour(
                Pc=Pc, Pd=Pd, thrust=thrust, Rt=Rt, Re=Re, n_int=n_int, n_ext=n_ext, lambd=lambd
            )
            return spike[-1,1]

        #Re_max above is only a starting guess -- it isn't guaranteed to
        #bracket the true root. Expand until the residual actually
        #changes sign before handing it to brentq.
        f_min = tip_residual(Re_min)
        f_max = tip_residual(Re_max)
        max_expansions = 50
        expansions = 0
        while f_min * f_max > 0 and expansions < max_expansions:
            Re_max *= 2
            f_max = tip_residual(Re_max)
            expansions += 1
        if f_min * f_max > 0:
            raise RuntimeError(
                f"Could not bracket a spike-tip-closing Re after {max_expansions} "
                f"bracket expansions (Re_min={Re_min:.4g} f={f_min:.4g}, "
                f"Re_max={Re_max:.4g} f={f_max:.4g}) -- no root in range, not just a "
                f"bad starting guess."
            )

        Re_sol = brentq(tip_residual, Re_min, Re_max, xtol=1e-8)

        (spike_arr, cowl_arr, At, er, mdot, state_bell, state_ext1, state_ref, state_ext2,
         chars_bell, chars_ext1, chars_ref, chars_ext2) = self.contour(
            Pc=Pc, Pd=Pd, thrust=thrust, Rt=Rt, Re=Re_sol, n_int=n_int, n_ext=n_ext, lambd=lambd
        )

        L = spike_arr[-1,1]
        Isp = thrust/(9.81*mdot)

        if plot:
            #Wall contours
            plt.plot(spike_arr[:,0], spike_arr[:,1], 'b-', linewidth=1.5, label='spike')
            plt.plot(cowl_arr[:,0], cowl_arr[:,1], 'r-', linewidth=1.5, label='Cowl')

            #MOC mesh nodes, one color per region, so the mesh structure
            #itself is inspectable rather than just the final wall contours
            #plt.scatter(state_bell[:,0], state_bell[:,1], s=4, c='tab:green', label='Bell mesh')
            #plt.scatter(state_ext1[:,0], state_ext1[:,1], s=4, c='tab:orange', label='External 1 mesh')
            #plt.scatter(state_ref[:,0], state_ref[:,1], s=4, c='tab:purple', label='Reflection mesh')
            #plt.scatter(state_ext2[:,0], state_ext2[:,1], s=4, c='tab:brown', label='External 2 mesh')

            #Characteristic lines, color-matched to each region's nodes
            #above, so crossings between regions are actually visible
            #def plot_chars(chars, color, label):
            #    first = True
            #    for seg in chars:
            #        (x0, y0), (x1, y1) = seg
            #        plt.plot([x0, x1], [y0, y1], color=color, linewidth=0.4, alpha=0.6,
            #                 label=label if first else None)
            #        first = False

            #plot_chars(chars_bell, 'tab:green', 'Bell chars')
            #plot_chars(chars_ext1, 'tab:orange', 'External 1 chars')
            #plot_chars(chars_ref, 'tab:purple', 'Reflection chars')
            #plot_chars(chars_ext2, 'tab:brown', 'External 2 chars')

            plt.axhline(0, color='k')
            plt.axis('equal')
            plt.grid()
            plt.legend()
            plt.show()

        return spike_arr, cowl_arr, L, Re_sol, mdot, Isp