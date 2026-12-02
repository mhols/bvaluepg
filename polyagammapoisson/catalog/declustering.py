"""Nearest-neighbour earthquake declustering using tgoebel's clustering code.

https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.101.018501
https://github.com/tgoebel/clustering-analysis
https://zaliapin.github.io/pubs/Zaliapin_Ben-Zion_JGR20.pdf
"""

import numpy as np
import pandas as pd

from .tgoebel_clustering_analysis import EqCat, clustering


def _background_mask(eqcat, Mc, f_eta_0):
    if np.size(eqcat.data["N"]) < 2:
        return np.ones(np.size(eqcat.data["N"]), dtype=bool)

    # Give co-located events distinct longitudes in the working catalogue.
    locations = pd.DataFrame({"lon": eqcat.data["Lon"], "lat": eqcat.data["Lat"]})
    offsets = locations.groupby(["lon", "lat"], sort=False).cumcount().to_numpy()
    eqcat.data["Lon"] = eqcat.data["Lon"] + offsets * 1e-10

    distances = clustering.NND_eta(eqcat, {"D": 1.6, "b": 1.0, "Mc": Mc}, verbose=True)
    triggered = np.log10(distances["aNND"]) < f_eta_0
    # Excluding linked children retains both cluster roots and isolated events.
    return ~np.isin(eqcat.data["N"], distances["aEqID_c"][triggered])


def get_background_events(file_in, Mc=None, f_eta_0=None):
<<<<<<< HEAD
    eqCat = EqCat.EqCat()

    #file_in = "italy_ingv_rotated_rect_events.mat"
    # Mmin, Mmax = 2.5, None
    # tmin, tmax = 2015, 2026.5

    #ORIGINAL_CATALOG_FILE = "italy_ingv_m2point5_2015-2026.txt" # 'italy_ingv_rotated_rect_events.csv'




    #=================================2==============================================
    #                            load data, select events
    #================================================================================
    eqCat.loadMatBin( f"{file_in}")
    #print(  'total no. of events', eqCat.size())
    #eqCat.selectEvents( Mmin, Mmax, 'Mag')
    #eqCat.selectEvents( tmin, tmax, 'Time')
    #print( 'no. of events after Mag/Time selection', eqCat.size())





    

    #=================================3==============================================
    #                          test plot with Basemap
    #================================================================================
    # b_map = True
    #  projection = 'cyl'
    #     xmin,xmax = eqCat.data['Lon'].min(), eqCat.data['Lon'].max()
    #     ymin,ymax = eqCat.data['Lat'].min(), eqCat.data['Lat'].max()
    #     if b_map:
    #         # setup equi distance basemap.
    #         m = Basemap( llcrnrlat  =  ymin,urcrnrlat  =  ymax,
    #                     llcrnrlon  =  xmin,urcrnrlon  =  xmax,
    #                     projection = projection,lat_0=(ymin+ymax)*.5,lon_0=(xmin+xmax)*.5,
    #                     resolution = 'l')
    #         m.drawstates( linewidth = 1)
    #         m.drawcoastlines( linewidth= 2)
    #         a_x, a_y = m( eqCat.data['Lon'], eqCat.data['Lat'])
    #         m.plot( a_x, a_y, 'ko', ms = 1)
    #         sel6 = eqCat.data['Mag'] >= 6
    #         m.plot( a_x[sel6], a_y[sel6], 'ro', ms = 8, mew= 1.5, mfc = 'none')

    #         m.drawmeridians( np.linspace( int(xmin), xmax, 4),labels=[False,False,False,True],
    #                         fontsize = 12, fmt = '%.1f')
    #         m.drawparallels( np.linspace( int(ymin), ymax, 4),labels=[True,False,False,False],
    #                         fontsize = 12, fmt = '%.2f')

    #         plt.savefig( file_in.replace( 'mat', 'png'))



    # ============================================================
    # NEAREST-NEIGHBOR DECLUSTERING
    # ============================================================

    # set parameters:fractal dimension and b-value
    dPar  = {   # fractal dimension and b for eq. (1) in Zaliapin & Ben-Zion
                'D'           : 1.6, # TODO: - these values should be contrained independently
                'b'           : 1.0, # can be estimated  using: https://github.com/tgoebel/magnitude-distribution for b-value
                'Mc'          : Mc,
                #=================plotting==============
                # these parameters rarely have to be changes
                'eta_binsize' :  .3,
                # 'xmin' : -13, 'xmax' : 0,
            }


    #================================================================================
    #                           to cartesian coordinates
    #================================================================================
    # two ways to do the distance comp: 1 project into equal distance azimuthal , comp Cartersian distance in 3D
    #                                   2 get surface distance from lon, lat (haversine), use pythagoras to include depth
    #if b_map:
    #    eqCat.toCart_coordinates( projection = 'eqdc')
    #    print( 'convert to cartesian using equi-distant projection')
    #==================================2=============================================
    #                       compute space-time-magnitude distance, histogram
    #================================================================================
    #eqCat.data['Z'] = eqCat.data['Depth']
    #print('depth range: ', eqCat.data['Z'].min(), eqCat.data['Z'].max())
    # Give co-located events distinct longitudes in the temporary catalogue.
    # The vendored correction replaces longitudes, so leave it disabled.
    locations = pd.DataFrame({"lon": eqCat.data["Lon"], "lat": eqCat.data["Lat"]})
    offsets = locations.groupby(["lon", "lat"], sort=False).cumcount().to_numpy()
    eqCat.data["Lon"] = eqCat.data["Lon"] + offsets * 1e-10
    dNND = clustering.NND_eta(eqCat, dPar, verbose=True)
    ###histogram
    aBins        = np.arange( -13, 1, dPar['eta_binsize'], dtype = float)
    aHist, aBins = np.histogram( np.log10( dNND['aNND'][dNND['aNND']>0]), aBins)
    aBins = aBins[0:-1] + dPar['eta_binsize']*.5
    # # correct for binsize
    aHist = aHist/dPar['eta_binsize']
    # # to pdf (prob. density)
    aHist /= eqCat.size()
    # #=================================3==============================================
    # #                            save results
    # #================================================================================
    # import scipy.io
    # NND_file = '%s_NND_Mc_%.1f.mat'%( file_in.split('.')[0], dPar['Mc'])
    # print( 'save file', NND_file)
    # scipy.io.savemat( NND_file, dNND, do_compression  = True)

    # #=================================4==============================================
    # #                          plot histogram
    # #================================================================================
    # # load eta_0 value - only for plotting purposes
    # catalog_stem = Path(file_in).stem
    # eta_0_file = f"{catalog_stem}_Mc_{dPar['Mc']:.1f}_eta_0.txt"

    # if os.path.isfile( eta_0_file):
    #     print( 'load eta_0 from file'),
    #     f_eta_0 = np.loadtxt( eta_0_file, dtype = float)
    #     print( 'eta_0',f_eta_0)
    # else:
    #     f_eta_0 = -4.6
    #     print( 'could not find eta_0 file', eta_0_file, 'use value: ', f_eta_0)

    # fig, ax = plt.subplots()
    # ax.plot( vBin, vHist, 'ko')
    # ax.bar( aBins, aHist, width =.8*dPar['eta_binsize'], align = 'edge', color = '.5', label = 'Mc = %.1f'%( dPar['Mc']))
    # ax.plot( [f_eta_0, f_eta_0], ax.get_ylim(), 'w-',  lw = 2, label = '$N_\mathrm{tot}$=%i'%( eqCat.size()))
    # ax.plot( [f_eta_0, f_eta_0], ax.get_ylim(), 'r--', lw = 2, label = '$N_\mathrm{cl}$=%i'%( dNND['aNND'][dNND['aNND']<1e-5].shape[0]))

    # plt.show()
    # ax.legend( loc = 'upper left')
    # ax.set_xlabel( 'NND, log$_{10} \eta$')
    # ax.set_ylabel( 'Number of Events')
    # ax.grid( 'on')
    # ax.set_xlim( dPar['xmin'], dPar['xmax'])



    # # ============================================================
    # # separate clusters from independent background and compile event families
    # # ============================================================

    dPar['eta_0'] = f_eta_0
    # print( 'similarity threshold', dPar['eta_0'])

    # catalog_stem = Path(file_in).stem
    # clust_file = f"{catalog_stem}_Mc_{dPar['Mc']:.1f}_clusters.mat"
    
    dNND['aNND'] = np.log10( dNND['aNND'])
    # Keep cluster roots and independent events by excluding linked children.
    a_ID_skip = np.unique(dNND['aEqID_c'][dNND['aNND'] < dPar['eta_0']])

    # Boolean masks on the selected catalogue
    is_skip = np.isin(eqCat.data['N'], a_ID_skip)
    is_keep = ~is_skip

    return is_keep

    # print("Kept events   :", is_keep.sum())
    # print("Skipped events:", is_skip.sum())

    # # Save CSV with original HORUS structure plus kept column
    # catalog_stem = Path(file_in).stem
    # csv_file = f"{catalog_stem}_declustered_Mc_{dPar['Mc']:.1f}_eta_{dPar['eta_0']:.2f}.csv"

    # save_original_structure_csv(
    #     ORIGINAL_CATALOG_FILE,
    #     eqCat,
    #     is_keep,
    #     Mmin,
    #     Mmax,
    #     tmin,
    #     tmax,
    #     csv_file,
    # )
    # #=================================4==========================================================================
    # #                           save results
    # #============================================================================================================
    # scipy.io.savemat( os.path.join( clust_file), dClust, do_compression=True)


    # # ============================================================
    # #  Diagnostics Plots
    # # ============================================================

    # #=======event-pair density in r-T============================
    # catChild=  EqCat()
    # catParent= EqCat()
    # catChild.copy(  eqCat)
    # catParent.copy( eqCat)
    # catChild.selEventsFromID(    dNND['aEqID_c'], repeats = True)
    # catParent.selEventsFromID(   dNND['aEqID_p'], repeats = True)
    # print( 'size of offspring catalog', catChild.size(), 'size of parent cat', catParent.size())  

    # #compute re-scaled interevent times and distances
    # a_R, a_T = clustering.rescaled_t_r(catChild, catParent, dPar)
    # # plot event pair density 
    # fig = clustering.plot_R_T( a_T, a_R, f_eta_0)



    # #========================== spanning tree======================================================

    # plt.figure( 1)
    # ax = plt.subplot(111)  
    # for iEv in range( catParent.size()):
    #     print( f"MS-ID, {int(catParent.data['N'][iEv]):d}, t-Par: {catParent.data['Time'][iEv]:.5f},'t-child', {eqCat.data['Time'][iEv]:.5f}", end= "\r")

    #     if dNND['aNND'][iEv] < dPar['eta_0']:#triggered cluster
    #         ax.plot( [catParent.data['Time'][iEv]], [catParent.data['Lat'][iEv]], 'ro', ms = 12, alpha = .2)
    #         ax.plot( [catParent.data['Time'][iEv],catChild.data['Time'][iEv]],
    #                 [catParent.data['Lat'][iEv], catChild.data['Lat'][iEv]], 'k-', marker = 'o', ms = 4, mew =1, mfc = 'none')
    #     else: # independent events
    #         ax.plot( [catChild.data['Time'][iEv]], [catChild.data['Lat'][iEv]], 'bo', ms = 5, alpha = .6)


    # N_tot = eqCat.size()
    # print('total no. of events', N_tot)


    # fig, ax = plt.subplots(figsize=(9, 8))

    # m = Basemap(
    #     llcrnrlat=ymin, urcrnrlat=ymax,
    #     llcrnrlon=xmin, urcrnrlon=xmax,
    #     projection=projection,
    #     lat_0=(ymin + ymax) * 0.5,
    #     lon_0=(xmin + xmax) * 0.5,
    #     resolution='l',
    #     ax=ax
    # )

    # m.drawstates(linewidth=1)
    # m.drawcoastlines(linewidth=2)

    # # Project coordinates
    # a_x, a_y = m(eqCat.data['Lon'], eqCat.data['Lat'])

    # # Plot skipped events first (so kept events appear on top)
    # m.plot(
    #     a_x[is_skip], a_y[is_skip],
    #     'o', ms=2, color='.1', alpha=0.5,
    #     label=f"Skipped / child ({is_skip.sum()})"
    # )

    # m.plot(
    #     a_x[is_keep], a_y[is_keep],
    #     'bo', ms=3, alpha=0.8,
    #     label=f"Kept / background ({is_keep.sum()})"
    # )



    # m.drawmeridians(
    #     np.linspace(int(xmin), xmax, 4),
    #     labels=[False, False, False, True],
    #     fontsize=12, fmt='%.1f'
    # )
    # m.drawparallels(
    #     np.linspace(int(ymin), ymax, 4),
    #     labels=[True, False, False, False],
    #     fontsize=12, fmt='%.2f'
    # )

    # plt.legend(loc='best')
    # plt.title(f"Declustering result, eta_0 = {dPar['eta_0']}")
    # plt.tight_layout()
    # plt.show()



=======
    """Return the background mask for a MATLAB-format earthquake catalogue."""
    eqcat = EqCat.EqCat()
    eqcat.loadMatBin(str(file_in))
    return _background_mask(eqcat, Mc, f_eta_0)
>>>>>>> 24632115519836558fd2b1964e22570014e19fbf


def decluster(df, Mc, f_eta_0):
    """Return a keep mask aligned with the normalized catalogue's input rows."""
    times = pd.to_datetime(df["Time"], errors="coerce").dt.tz_localize(None).dt.floor("us")
    locations = df[["Lon", "Lat", "MAG"]].apply(pd.to_numeric, errors="coerce")
    if times.isna().any() or locations.isna().any().any():
        raise ValueError("Declustering requires valid Time, Lon, Lat, and MAG values.")

    # CatalogMixin already sorts by Time. Sorting positions also supports
    # direct callers with unsorted input and preserves the mask's alignment.
    order = np.argsort(times.to_numpy(), kind="stable")
    times = times.iloc[order]
    years = times.dt.year
    year_start = pd.to_datetime(years.astype(str) + "-01-01")
    next_year_start = pd.to_datetime((years + 1).astype(str) + "-01-01")
    decimal_year = years + (times - year_start) / (next_year_start - year_start)

    eqcat = EqCat.EqCat()
    eqcat.data = {
        "N": order + 1,
        "Time": decimal_year.to_numpy(dtype=float),
        "Lon": locations["Lon"].to_numpy(dtype=float)[order],
        "Lat": locations["Lat"].to_numpy(dtype=float)[order],
        "Mag": locations["MAG"].to_numpy(dtype=float)[order],
    }
    keep = np.empty(len(df), dtype=bool)
    keep[order] = _background_mask(eqcat, Mc, f_eta_0)
    return keep
