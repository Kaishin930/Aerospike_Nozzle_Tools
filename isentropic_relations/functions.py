import numpy as np
from rocketcea.cea_obj_w_units import CEA_Obj
from scipy.optimize import brentq

class isentropic_eq:
    def __init__(self, phi=1.2, stoich = 1.0, MR=1.0, mode = 'ER', oxName='LOX', fuelName='RP1'):
        if mode == 'ER':
            if oxName == 'LOX' and fuelName == 'RP1':
                stoich = 3.48
            elif oxName == 'LOX' and fuelName == 'CH4':
                stoich = 4.00
            elif oxName == 'LOX' and fuelName == 'H2':
                stoich = 8.00
            elif oxName == 'LOX' and fuelName == 'Ethanol':
                stoich = 2.09
            elif oxName == 'LOX' and fuelName == 'Isopropanol':
                stoich = 2.40
            elif oxName == 'LOX' and fuelName == 'Methanol':
                stoich = 1.50
            elif oxName == 'LOX' and fuelName == 'Propane':
                stoich = 3.64
            elif oxName == 'LOX' and fuelName == 'N2H4':
                stoich = 1.00
            elif oxName == 'LOX' and fuelName == 'MMH':
                stoich = 1.60
            elif oxName == 'LOX' and fuelName == 'UDMH':
                stoich = 2.13
            elif oxName == 'N2O4' and fuelName == 'N2H4':
                stoich = 1.44
            elif oxName == 'N2O4' and fuelName == 'MMH':
                stoich = 2.36
            elif oxName == 'N2O4' and fuelName == 'UDMH':
                stoich = 3.11
            elif oxName == 'N2O' and fuelName == 'Ethanol':
                stoich = 3.13
            elif oxName == 'N2O' and fuelName == 'Isopropanol':
                stoich = 3.59
            self.MR = stoich / phi
        elif mode == 'MR':
            self.MR = MR
        else:
            raise ValueError('Unsupported mode')

        self.cea = CEA_Obj(
            oxName=oxName, fuelName=fuelName,
            cstar_units='m/s', pressure_units='Pa',
            temperature_units='K', sonic_velocity_units='m/s',
            specific_heat_units='J/kg-K',
        )
    
    def getCEAProps(self, Pc):
        cstar   = self.cea.get_Cstar(Pc=Pc, MR=self.MR)
        Tc      = self.cea.get_Tcomb(Pc=Pc, MR=self.MR)
        molar_m, gamma = self.cea.get_Throat_MolWt_gamma(Pc=Pc, MR=self.MR)
        return cstar, Tc, molar_m, gamma

    def MtoV(self, M, Tc, molar_m, gamma):
        R = 8.314  # J/mol-K
        return M * np.sqrt(gamma * R * Tc / (molar_m / 1000))

    def getEps(self, M, g):
        return (1/M) * ((2/(g+1)) * (1 + (g-1)/2 * M**2))**((g+1)/(2*(g-1)))
    
    def getPeOvPc(self, M, g):
        return (1 + (g-1)/2 * M**2)**(-g/(g-1))
    
    def getTeOvTc(self, M, g):
        return (1 + (g-1)/2 * M**2)**(-1)
    
    def rhoOvrhoe(self, M, g):
        return (1 + (g-1)/2 * M**2)**(-1/(g-1))
    
    def CF_isentropic(self, Mi, Pa, Pc, g):
        momentum_sq = (
            2*g**2 / (g-1) *
            (2/(g+1))**((g+1)/(g-1)) *
            (1 - 1/(1 + (g-1)/2 * Mi**2))
        )
        momentum = np.sqrt(max(momentum_sq, 0.0))
        Pe  = Pc * (1 + (g-1)/2 * Mi**2)**(-g/(g-1))
        eps = self.getEps(Mi, g)
        return momentum + (Pe - Pa) / Pc * eps
    
    def getEpsfromPePc(self, Pe, Pc, g):
        def npr_eq(M):
            PeOvPc = self.getPeOvPc(M, g)
            return PeOvPc - Pe/Pc
        
        Me = brentq(npr_eq, 1 + 1e-10, 1e6)
        
        return Me, self.getEps(Me, g)
    
    def getNu(self, M, g):
        if M <= 1:
            return 0.0
        return (np.sqrt((g+1)/(g-1)) *
                np.arctan(np.sqrt((g-1)/(g+1) * (M**2-1))) -
                np.arctan(np.sqrt(M**2-1)))

    def getMachfromNu(self, nu, g):
        from scipy.optimize import brentq
        if nu < 0:
            raise ValueError(f"Negative Prandtl-Meyer angle: nu={nu}")
        if nu == 0:
            return 1.0
        def nu_eq(M):
            return self.getNu(M, g) - nu
        return brentq(nu_eq, 1.0 + 1e-10, 1e6)

    def getNufromPeOvPc(self, Pe, Pc, gamma):
        def func(M):
            return self.getPeOvPc(M, gamma) - (Pe/Pc)
        M = brentq(func, 1 + 1e-10, 1e6)
        return self.getNu(M, gamma)

    def getMufromNu(self, nu, g):
        M = self.getMachfromNu(nu, g)
        return np.arcsin(min(1.0 / M, 1.0))