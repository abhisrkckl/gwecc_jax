import jax.numpy as jnp


def antenna_pattern(pos, gwra, gwsindec):
    x, y, z = pos

    sin_phi = jnp.sin(gwra)
    cos_phi = jnp.cos(gwra)

    sin_theta = jnp.sqrt(1.0 - gwsindec**2)
    cos_theta = gwsindec

    m_dot_pos = sin_phi * x - cos_phi * y
    n_dot_pos = -cos_theta * cos_phi * x - cos_theta * sin_phi * y + sin_theta * z
    omhat_dot_pos = -sin_theta * cos_phi * x - sin_theta * sin_phi * y - cos_theta * z

    denom = 1.0 + omhat_dot_pos

    fplus = 0.5 * (m_dot_pos**2 - n_dot_pos**2) / denom
    fcross = (m_dot_pos * n_dot_pos) / denom

    return fplus, fcross, -omhat_dot_pos
