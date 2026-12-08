from gwecc_jax.orbital_phase import mikkola, kepler, true_anomaly_diff, orbital_phase
import jax.numpy as jnp
import jax


def test_mikkola_kepler():
    # Test that mikkola solves Kepler's equation
    e_values = jnp.linspace(0.01, 0.9, 10)
    l_values = jnp.linspace(0, 2 * jnp.pi, 10)

    for e in e_values:
        for l in l_values:
            u = mikkola(e, l)
            l_reconstructed = kepler(e, u)
            assert jnp.isclose(
                l, l_reconstructed, rtol=1e-6
            ), f"Failed for e={e}, l={l}"


def test_mikkola_derivative():
    # Test that the derivative of mikkola is consistent with the derivative of kepler
    e_values = jnp.linspace(0.01, 0.9, 10)
    l_values = jnp.linspace(0, 2 * jnp.pi, 10)

    for e in e_values:
        for l in l_values:
            u = mikkola(e, l)
            du_de = jax.grad(mikkola, argnums=0)(e, l)
            du_dl = jax.grad(mikkola, argnums=1)(e, l)

            denom = 1 - e * jnp.cos(u)
            du_de_expected = jnp.sin(u) / denom
            du_dl_expected = 1 / denom

            assert jnp.isclose(
                du_de, du_de_expected, rtol=1e-6
            ), f"Failed for e={e}, l={l} (du/de)"
            assert jnp.isclose(
                du_dl, du_dl_expected, rtol=1e-6
            ), f"Failed for e={e}, l={l} (du/dl)"


def test_true_anomaly_diff():
    # Test that true_anomaly_diff returns the expected values for known inputs
    e_values = jnp.array([0.1, 0.5, 0.9])
    u_values = jnp.array([0.0, jnp.pi / 4, jnp.pi / 2])

    for e in e_values:
        for u in u_values:
            v_u = true_anomaly_diff(e, u)
            # Check that v_u is within the expected range
            assert -jnp.pi <= v_u <= jnp.pi, f"Failed for e={e}, u={u}"


def test_true_anomaly_diff_small_e():
    # Test that true_anomaly_diff behaves correctly for small eccentricities
    e_values = jnp.array([1e-10, 1e-8, 1e-6])
    u_values = jnp.array([0.0, jnp.pi / 4, jnp.pi / 2])

    for e in e_values:
        for u in u_values:
            v_u = true_anomaly_diff(e, u)
            # For small e, v should be approximately equal to u
            assert jnp.isclose(v_u, 0, atol=1e-4), f"Failed for small e={e}, u={u}"


def test_true_anomaly_diff_derivative():
    e_values = jnp.array([0.0, 0.1, 0.5, 0.9])
    u_values = jnp.linspace(0.0, 2 * jnp.pi, 10)

    for e in e_values:
        # JAX derivative with respect to u
        dv_u_du_jax = jax.vmap(jax.grad(lambda u: true_anomaly_diff(e, u)))(u_values)

        # Analytical derivative
        dv_u_du_analytical = jnp.sqrt(1 - e**2) / (1 - e * jnp.cos(u_values)) - 1

        assert jnp.allclose(
            jnp.asarray(dv_u_du_jax),
            jnp.asarray(dv_u_du_analytical),
        )


def test_orbital_phase():
    # Test that orbital_phase returns expected values for known inputs
    e = 0.5
    n = 1e-8
    l = jnp.pi / 4
    γ = 0.1
    M = 1000
    η = 0.25

    u, w = orbital_phase(e, n, l, γ, M, η)

    # Check that the outputs are within expected ranges
    assert -jnp.pi <= u - l <= jnp.pi, f"Failed for u={u}"
    assert -jnp.pi <= w - γ <= jnp.pi, f"Failed for w={w}"
