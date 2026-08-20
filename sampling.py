"""
sampling.py

Generates disturbance samples for the two-class (contact-above vs.
contact-below) classification problem.

INTEGRATION POINT: replace `bump_deform_magnet` below with your existing
anisotropic Gaussian-bump deformation logic (the one already driving your
Jacobian / anti-aliasing sampling in geometry.py). It should take a
magnet's nominal position/orientation plus a contact event and return the
perturbed position/orientation.
"""

import numpy as np

RNG = np.random.default_rng(0)


def sample_contact(f_min, f_max, z_range, n_samples, rng=RNG):
    """Sample (force, axial_position, angular_position) triples for
    contacts on the outer wall within z_range.

    f_min excludes near-zero-force contacts (unreliable-to-classify
    region) from the training/eval distribution entirely.
    """
    forces = rng.uniform(f_min, f_max, n_samples)
    z = rng.uniform(z_range[0], z_range[1], n_samples)
    theta = rng.uniform(0, 2 * np.pi, n_samples)
    return forces, z, theta


def bump_deform_magnet(magnet_nominal_pos, magnet_nominal_orient,
                        contact_force, contact_z, contact_theta):
    """
    Simple placeholder deformation model for demonstration.

    This function perturbs the magnet position in the azimuthal plane and
    nudges the axial coordinate toward the sampled contact location. The
    exact physics should be replaced with your real elastic/magnetic
    deformation model once you have it.
    """
    pos = np.asarray(magnet_nominal_pos, dtype=float).copy()
    orient = np.asarray(magnet_nominal_orient, dtype=float).copy()

    # Small bump in the azimuthal plane that depends on force and contact angle.
    bump_scale = 0.05 * float(contact_force)
    pos[0] += bump_scale * np.cos(contact_theta)
    pos[1] += bump_scale * np.sin(contact_theta)

    # Small axial displacement toward the contact z position.
    pos[2] += 0.02 * (float(contact_z) - pos[2])

    # Slight orientation perturbation to encode the contact direction.
    orient += 0.05 * np.array([np.cos(contact_theta), np.sin(contact_theta)])
    return pos, orient


def generate_class_samples(magnets_above, magnets_below, n_samples,
                            f_min, f_max, above_z_range, below_z_range,
                            deform_fn, simultaneous=False):
    """
    Returns (class_a_configs, class_b_configs).

    Each config is a tuple (above_list, below_list) where each list
    holds per-magnet {'pos':..., 'orient':...} dicts.

    If simultaneous is False:
        class_a = contact ABOVE the sensor (above magnets perturbed)
        class_b = contact BELOW the sensor (below magnets perturbed)
    If simultaneous is True:
        class_a = primary contact above + secondary contact below
        class_b = primary contact below + secondary contact above
    """
    forces_a, z_a, theta_a = sample_contact(f_min, f_max, above_z_range, n_samples)
    forces_b, z_b, theta_b = sample_contact(f_min, f_max, below_z_range, n_samples)

    class_a_configs = []
    for fa, za, tha, fb, zb, thb in zip(forces_a, z_a, theta_a, forces_b, z_b, theta_b):
        if simultaneous:
            cfg_above = [
                dict(zip(('pos', 'orient'), deform_fn(m['pos'], m['orient'], fa, za, tha)))
                for m in magnets_above
            ]
            cfg_below = [
                dict(zip(('pos', 'orient'), deform_fn(m['pos'], m['orient'], fb, zb, thb)))
                for m in magnets_below
            ]
        else:
            cfg_above = [
                dict(zip(('pos', 'orient'), deform_fn(m['pos'], m['orient'], fa, za, tha)))
                for m in magnets_above
            ]
            cfg_below = [{'pos': m['pos'], 'orient': m['orient']} for m in magnets_below]
        class_a_configs.append((cfg_above, cfg_below))

    class_b_configs = []
    for fa, za, tha, fb, zb, thb in zip(forces_a, z_a, theta_a, forces_b, z_b, theta_b):
        if simultaneous:
            cfg_above = [
                dict(zip(('pos', 'orient'), deform_fn(m['pos'], m['orient'], fa, za, tha)))
                for m in magnets_above
            ]
            cfg_below = [
                dict(zip(('pos', 'orient'), deform_fn(m['pos'], m['orient'], fb, zb, thb)))
                for m in magnets_below
            ]
        else:
            cfg_above = [{'pos': m['pos'], 'orient': m['orient']} for m in magnets_above]
            cfg_below = [
                dict(zip(('pos', 'orient'), deform_fn(m['pos'], m['orient'], fb, zb, thb)))
                for m in magnets_below
            ]
        class_b_configs.append((cfg_above, cfg_below))

    return class_a_configs, class_b_configs
