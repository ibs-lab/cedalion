Photogrammetry
==============

.. py:currentmodule:: cedalion.geometry.photogrammetry.anonymization

Tools for working with photogrammetry head scans.

See the `video tutorial <https://www.youtube.com/watch?v=PMBUWHnLXUo>`_ for a
walkthrough of the photogrammetry workflow.

cedalion.geometry.photogrammetry.anonymization
--------------------------------------------------

Photogrammetry scans capture the whole face, so they identify the
subject. To share or archive fNIRS head scans you have to remove the facial
geometry while keeping the parts co-registration needs: the optode-cap region
and the five anatomical landmarks (Nz, Iz, Cz, LPA, RPA).

This module does that by deletion, not blurring. It cuts away the facial
vertices and the triangles that touch them, then rebuilds the texture so the
exported image carries no face pixels either. What is gone is gone, which is
the property you want for data protection.

The entry point is :func:`anonymize_scan`. Pass it a raw scan surface and the
five landmarks and it returns the anonymized surface plus landmarks, ready for
:func:`save_anonymized_scan`. Every intermediate step is also exported, so you
can re-run or inspect a single stage without reimplementing the chain.
:func:`anonymize_scan` chains the following steps:

1. :func:`isolate_head` strips shoulders and body with a sphere around the head
   center, the midpoint of Cz and the LPA-RPA midpoint. The center comes from
   the landmarks, so this works in any orientation of the scan.
2. :func:`align_to_ctf` maps the mesh and landmarks into the CTF coordinate
   system (+X anterior, +Y left, +Z up, origin at the LPA-RPA midpoint).
   Degenerate landmarks (LPA equal to RPA, or Nz on the LPA-RPA line) raise a
   ``ValueError`` instead of producing a silent NaN transform. Mirrored
   landmarks raise a ``ValueError`` too, which happens when Nz and Iz are
   swapped, LPA and RPA are swapped, or the scan is mirrored. With Nz and Iz
   swapped the mask would cut the back of the head and keep the face, and with
   LPA and RPA swapped the co-registration would mirror the head.
3. :func:`detect_cap_boundary` finds the Z height where the EEG cap front edge
   sits so the mask can be clamped below it, with a failsafe for flush caps.
   Tune it through :class:`CapDetectionParams`.
4. :func:`face_mask_from_landmarks` unions the forward face region with two ear
   spheres, both clamped below the cap, then carves out preservation spheres
   around each landmark and a midline nasion strip.
5. :func:`delete_masked_vertices` drops the masked triangles and
   :func:`revert_to_einstar_frame` maps the result back into the scanner
   coordinate system.

A post-condition guards against pathological inputs: if masking removes more
than a configurable fraction of the mesh, :func:`anonymize_scan` raises a
``RuntimeError`` rather than handing back a near-empty surface. It raises a
``RuntimeError`` too when the mask selects no vertex, so that a scan doesn't come
back unchanged. This happens when the coordinates of the scan aren't in mm, e.g. a
scan in m read with the mm default.

Input and output stay in the scanner coordinate system that
:func:`cedalion.io.read_einstar_obj` produces (``crs="digitized"``); the CTF
frame is used only inside the pipeline. ``anonymize_scan`` checks that the
surface and the landmarks share a CRS before it starts, so a frame mismatch
fails loudly instead of corrupting the geometry. It also raises a
``ValueError`` when a landmark lies more than 10 mm from the nearest vertex of
the scan, which happens with the landmarks of another scan or in the wrong
units. Pass ``return_frame="ctf"`` to get the aligned frame back instead of the
scanner one.

A minimal run:

.. code-block:: python

   import cedalion
   import cedalion.io
   from cedalion.geometry.photogrammetry.anonymization import (
       anonymize_scan,
       save_anonymized_scan,
   )

   # Units of the coordinates in the file: Einstar writes mm, Scaniverse m.
   # The anonymization works in mm, so the scan is scaled to mm.
   scan_units = cedalion.units.mm
   surface = cedalion.io.read_einstar_obj("scan.obj", units=scan_units)
   surface.mesh.apply_scale((1 * scan_units).to(cedalion.units.mm).magnitude)
   surface.units = cedalion.units.mm

   # landmarks in mm, in the frame of the scan scaled to mm
   landmarks = cedalion.io.load_tsv("landmarks.tsv", crs="digitized", units="mm")
   surface_anon, landmarks_anon = anonymize_scan(surface, landmarks)

   # For a textured .obj this writes scan_anon.obj (in mm) + .mtl + a sanitized
   # .jpg whose face-region pixels are blacked out.
   save_anonymized_scan(surface_anon, "scan_anon.obj")

Examples
--------

.. nbgallery::

   ../examples/head_models/55_photogrammetry_anonymization
