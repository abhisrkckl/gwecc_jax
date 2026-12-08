import jax.numpy as jnp
from astropy import units as u
from astropy import constants as c

from .orbital_evolution import evolve_orbit
from .orbital_phase import orbital_phase
from .antenna_pattern import antenna_pattern

def residual_PQR(e, u):
    su = jnp.sin(u)
    cu = jnp.cos(u)
    c2u = cu * cu - su * su

    P = (jnp.sqrt(1 - e**2) * (c2u - e * cu)) / (1 - e * cu)
    Q = (((e**2 - 2) * cu + e) * su) / (1 - e * cu)
    R = e * su

    return P, Q, R


def residual_A(e, u, ω):
    s2ω = jnp.sin(2 * ω)
    c2ω = jnp.cos(2 * ω)

    P, Q, R = residual_PQR(e, u)

    sA0 = R
    sA1 = -P * s2ω + Q * c2ω
    sA2 = P * c2ω + Q * s2ω

    return sA0, sA1, sA2


def residual_px(e, u, ω, cosi):
    c0, c1, c2 = 1 - cosi**2, 1 + cosi**2, 2 * cosi
    sA0, sA1, sA2 = residual_A(e, u, ω)
    return c0 * sA0 + c1 * sA1, c2 * sA2

def make_eccentric_pta_signal(tref, psrterm=True):

    kpc_to_s = (u.kpc / c.c).to_value(u.s)
    Msun_to_s = (c.G * u.M_sun / c.c**3).to_value(u.s)

    def eccentric_pta_signal(
        toas,
        pos,
        gwra,
        gwsindec,
        cosinc,
        psi,
        log10_S0,
        log10_M,
        eta,
        log10_F0,
        e0,
        gamma0,
        gammap,
        l0,
        lp,
        dp,
    ):
        Fp, Fx, cosmu = antenna_pattern(pos, gwra, gwsindec)
        F = jnp.array([Fp, Fx])

        cos_2psi = jnp.cos(2 * psi)
        sin_2psi = jnp.sin(2 * psi)
        Fp_psi = Fp * cos_2psi - Fx * sin_2psi
        Fx_psi = Fp * sin_2psi + Fx * cos_2psi

        M = 10**log10_M * Msun_to_s
        
        S0 = 10**log10_S0

        n0 = 2 * jnp.pi * 10**log10_F0        

        # Earth term
        tE = toas - tref
        e_E, n_E, l_E, γ_E = evolve_orbit(M, eta, e0, n0, l0, gamma0, tE)
        u_E, ω_E = orbital_phase(e_E, n_E, l_E, γ_E, M, eta)
        sp_E, sx_E = residual_px(e_E, u_E, ω_E, cosinc)
        S_E = S0 * jnp.cbrt(n0 / n_E)
        sE = S_E * (Fp_psi * sp_E + Fx_psi * sx_E)

        if not psrterm:
            return sE

        # Pulsar term
        dp = dp * kpc_to_s
        Deltap = dp * (1 - cosmu)
        tP = tE - Deltap
        e_P, n_P, l_P, γ_P = evolve_orbit(M, eta, e0, n0, lp, gammap, tP)
        u_P, ω_P = orbital_phase(e_P, n_P, l_P, γ_P, M, eta)
        sp_P, sx_P = residual_px(e_P, u_P, ω_P, cosinc)
        S_P = S0 * jnp.cbrt(n0 / n_P)
        sP = S_P * (Fp_psi * sp_P + Fx_psi * sx_P)

        return sE - sP

    return eccentric_pta_signal

        