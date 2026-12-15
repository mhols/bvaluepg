# Southern Italy earthquake grid

`southern_italy_grid.npz` contains the integer count array in its original
93-row by 141-column order, plot bounds and origin, and projected coastline
segments for the earthquake figures. It can be read with `numpy.load` using
its default `allow_pickle=False`.

The counts are derived from the Italian Seismological Instrumental and
Parametric Database (ISIDe) using the saved INGV text export for 2015–2026.
The analysis filters to earthquakes with reported magnitude at least 2.5,
applies nearest-neighbour declustering to the catalogue with
`D = 1.6`, `b = 1.0`, `Mc = 2.5` and `log10(eta_0) = -6.2`, then
restricts to the southern Italy window and bins the retained events in
5 km cells. The window is centred in a coordinate system with origin at
12.5° E, 42.5° N and rotation −45°. Its bounds are x from −450 to 250 km
and y from −650 to −190 km. The count
array was regenerated with the original workflow and checked cell by cell
against the available saved posterior archive. Reproduction starts from
this count array.

- ISIDe Working Group (2007), *Italian Seismological Instrumental and
  Parametric Database (ISIDe)*, Istituto Nazionale di Geofisica e
  Vulcanologia (INGV), [doi:10.13127/ISIDE](https://doi.org/10.13127/ISIDE),
  [dataset record](https://data.ingv.it/en/dataset/09), CC BY 4.0.
- [Original INGV catalogue query](https://webservices.ingv.it/fdsnws/event/1/query?format=text&starttime=2015-01-01&endtime=2026-05-19&minmagnitude=2.5&minlatitude=35&maxlatitude=49&minlongitude=5&maxlongitude=20).
  The live catalogue is updated over time.
- Coastline vectors are from Natural Earth 1:10m, transformed and clipped
  to the map area. [Natural Earth terms of use](https://www.naturalearthdata.com/about/terms-of-use/).
