import os
import gc
import numpy as np
import pandas as pd

from dwarfsom.dsigma import DSigma, Lens, Source, Random


if __name__ == "__main__":
    _SOM_data = "/data1/jliu/SOM-with-kids-dwarf-galaxy/data/SOM/"
    _KiDS_data = "/data1/jliu/SOM-with-kids-dwarf-galaxy/data/KiDS_DR4/"
    save_dir = "/data1/jliu/SOM-with-kids-dwarf-galaxy/data/GGL/"

    # region Construct lens1 and lens2
    dwarfs = pd.read_csv(_SOM_data + "kids_dwarfs.csv")
    dndz = pd.read_csv(_SOM_data + "dndz_by_mass_bins.csv")
    dndlogmstar = pd.read_csv(_SOM_data + "dndlogmstar_by_mass_bins.csv")

    lens1, lens2 = [
        Lens(
            ra=dwarfs[dwarfs["MASS_BIN"] == mass_bin]["RAJ2000"],
            dec=dwarfs[dwarfs["MASS_BIN"] == mass_bin]["DECJ2000"],
            dndz=(
                dndz["BIN_CENTRE"],
                dndz[f"MASS_BIN_{mass_bin}"],
            ),
            dndlogmstar=(
                dndlogmstar["BIN_CENTRE"],
                dndlogmstar[f"MASS_BIN_{mass_bin}"],
            ),
            w=dwarfs[dwarfs["MASS_BIN"] == mass_bin]["weight"],
        )
        for mass_bin in [1, 2]
    ]
    del dwarfs, dndz, dndlogmstar
    # endregion

    # region Construct source with KiDS-1000 LensFit gold WL catalogue
    # m_bias = {  # Kannawadi et al. (2019)
    #     1: -0.013,
    #     2: -0.010,
    #     3: -0.011,
    #     4:  0.007,
    #     5:  0.006,
    # }
    #
    # gold_WL = pd.read_csv(os.path.join(
    #     _KiDS_data,
    #     "KiDS_DR4.1_gold_WL_cat",
    #     "KiDS_DR4.1_ugriZYJHKs_SOM_gold_WL_cat.csv",
    # ))
    #
    # tomo_weights = np.ones(len(m_bias))
    # gold_WL["m"] = 0.
    # for tomo in range(1, 6):
    #     tomo_weights[tomo - 1] = float(
    #         gold_WL[gold_WL["TOMO_BIN"] == tomo]["weight"].sum()
    #     )
    #     gold_WL.loc[gold_WL["TOMO_BIN"] == tomo, "m"] = m_bias[tomo]
    #
    # for tomo in range(1, 6):
    #     z, tomo_dndz = np.loadtxt(
    #         os.path.join(
    #             _KiDS_data,
    #             "SOM_N_of_Z",
    #             f"K1000_NS_V1.0.0A_ugriZYJHKs_photoz_SG_mask_LF_svn_309c_2Dbins_v2_SOMcols_Fid_blindC_TOMO{tomo:d}_Nz.asc",
    #         ),
    #         skiprows=1,
    #         unpack=True,
    #     )
    #     if "dndz" not in locals():
    #         dndz = np.zeros((len(m_bias), len(z)))
    #     dndz[tomo - 1] = tomo_dndz
    #
    # tomo_bins = [2, 3, 4, 5]
    # tomo_bins_indices = [tomo - 1 for tomo in tomo_bins]
    #
    # dndz = (
    #     z,
    #     np.average(
    #         dndz[tomo_bins_indices],
    #         weights=tomo_weights[tomo_bins_indices],
    #         axis=0,
    #     ),
    # )
    #
    # mask = gold_WL["TOMO_BIN"] > 0
    #
    # for tomo in range(1, 6):
    #     if tomo not in tomo_bins:
    #         mask *= gold_WL["TOMO_BIN"] != tomo
    #
    # source = Source(
    #     ra=gold_WL[mask]["RAJ2000"],
    #     dec=gold_WL[mask]["DECJ2000"],
    #     e1=gold_WL[mask]["e1"],
    #     e2=gold_WL[mask]["e2"],
    #     w=gold_WL[mask]["weight"],
    #     dndz=dndz,
    #     m=gold_WL[mask].mean(),
    # )
    #
    # del gold_WL
    # gc.collect()
    # endregion

    # region Construct source with KiDS-1000 METACALIB WL catalogue
    m_bias = {  # Mijin et al. (2025) Table 2 m_final
        1: -0.0056,
        2: -0.0169,
        3: -0.0054,
        4: -0.0069,
        5: -0.0036,
    }
    response = {  # Mijin et al. (2025) Table 2 R
        1: 0.21,
        2: 0.19,
        3: 0.20,
        4: 0.19,
        5: 0.20,
    }

    import pyarrow.feather as feather
    table = feather.read_table(
        os.path.join(_KiDS_data, "KiDS_DR4.1_full_WL_cat.ftr"))
    metacal_WL = table.to_pandas()

    tomo_weights = np.ones(len(m_bias))
    metacal_WL["m"] = 0.
    metacal_WL["R"] = 1.
    for tomo in range(1, 6):
        tomo_weights[tomo - 1] = float(
            metacal_WL[metacal_WL["TOMO_BIN"] == tomo]["weight"].sum()
        )
        metacal_WL.loc[metacal_WL["TOMO_BIN"] == tomo, "m"] = m_bias[tomo]
        metacal_WL.loc[metacal_WL["TOMO_BIN"] == tomo, "R"] = response[tomo]

    for tomo in range(1, 6):
        z, tomo_dndz = np.loadtxt(
            os.path.join(
                "/disks/shear16/myoon/K1000_metacal_CS/CosmoWrapper_Outputs",
                f"K1000_NS_DIRcols_Fid_blindNONE_TOMO{tomo:d}_Nz.asc",
            ),
            skiprows=1,
            unpack=True,
        )
        if "dndz" not in locals():
            dndz = np.zeros((len(m_bias), len(z)))
        dndz[tomo - 1] = tomo_dndz

    tomo_bins = [2, 3, 4, 5]
    tomo_bins_indices = [tomo - 1 for tomo in tomo_bins]

    dndz = (
        z,
        np.average(
            dndz[tomo_bins_indices],
            weights=tomo_weights[tomo_bins_indices],
            axis=0,
        ),
    )

    mask = metacal_WL["TOMO_BIN"] > 0

    for tomo in range(1, 6):
        if tomo not in tomo_bins:
            mask *= metacal_WL["TOMO_BIN"] != tomo

    source = Source(
        ra=metacal_WL[mask]["RAJ2000"],
        dec=metacal_WL[mask]["DECJ2000"],
        e1=metacal_WL[mask]["e1"] / (1 + metacal_WL[mask]["m"]) / metacal_WL[mask]["R"],
        e2=metacal_WL[mask]["e2"] / (1 + metacal_WL[mask]["m"]) / metacal_WL[mask]["R"],
        w=metacal_WL[mask]["weight"],
        dndz=dndz,
    )

    del metacal_WL
    gc.collect()
    # endregion

    # region Construct source with KiDS-1000 METACALIB WL catalogue w. ZBIN 6
    # m_bias = {  # Mijin et al. (2025) Table 2 m_final
    #     1: -0.0056,
    #     2: -0.0169,
    #     3: -0.0054,
    #     4: -0.0069,
    #     5: -0.0036,
    #     6:  0.0000, # FIXME
    # }
    # response = {  # Mijin et al. (2025) Table 2 R
    #     1: 0.21,
    #     2: 0.19,
    #     3: 0.20,
    #     4: 0.19,
    #     5: 0.20,
    #     6: 0.17,
    # }
    #
    # import pyarrow.feather as feather
    #
    # table = feather.read_table(
    #     os.path.join(_KiDS_data, "KiDS_DR4.1_full_WL_cat.ftr"))
    # metacal_WL = table.to_pandas()
    #
    # metacal_WL_Z_6 = pd.read_csv(
    #     os.path.join(_KiDS_data, "Legacy_Zbin_6/KiDS_Legacy_new_cat_som_6Z_6.fits")
    # )
    #
    # metacal_WL = pd.concat([metacal_WL, metacal_WL_Z_6], ignore_index=True)
    #
    #
    # tomo_weights = np.ones(len(m_bias))
    # metacal_WL["m"] = 0.
    # metacal_WL["R"] = 1.
    # for tomo in range(1, 7):
    #     tomo_weights[tomo - 1] = float(
    #         metacal_WL[metacal_WL["TOMO_BIN"] == tomo]["weight"].sum()
    #     )
    #     metacal_WL.loc[metacal_WL["TOMO_BIN"] == tomo, "m"] = m_bias[tomo]
    #     metacal_WL.loc[metacal_WL["TOMO_BIN"] == tomo, "R"] = response[tomo]
    #
    # for tomo in range(1, 7):
    #     if tomo == 6:
    #         z, tomo_dndz = np.loadtxt(
    #             os.path.join(_KiDS_data, "Legacy_Zbin_6/Legacy_TOMO6_Nz.asc"),
    #             skiprows=1,
    #             unpack=True,
    #         )
    #     else:
    #         z, tomo_dndz = np.loadtxt(
    #             os.path.join(
    #                 "/disks/shear16/myoon/K1000_metacal_CS/CosmoWrapper_Outputs",
    #                 f"K1000_NS_DIRcols_Fid_blindNONE_TOMO{tomo:d}_Nz.asc",
    #             ),
    #             skiprows=1,
    #             unpack=True,
    #         )
    #     if "dndz" not in locals():
    #         dndz = np.zeros((len(m_bias), len(z)))
    #     dndz[tomo - 1] = tomo_dndz
    #
    # tomo_bins = [2, 3, 4, 5, 6]
    # tomo_bins_indices = [tomo - 1 for tomo in tomo_bins]
    #
    # dndz = (
    #     z,
    #     np.average(
    #         dndz[tomo_bins_indices],
    #         weights=tomo_weights[tomo_bins_indices],
    #         axis=0,
    #     ),
    # )
    #
    # mask = metacal_WL["TOMO_BIN"] > 0
    #
    # for tomo in range(1, 7):
    #     if tomo not in tomo_bins:
    #         mask *= metacal_WL["TOMO_BIN"] != tomo
    #
    # source = Source(
    #     ra=metacal_WL[mask]["RAJ2000"],
    #     dec=metacal_WL[mask]["DECJ2000"],
    #     e1=metacal_WL[mask]["e1"] / (1 + metacal_WL[mask]["m"]) /
    #        metacal_WL[mask]["R"],
    #     e2=metacal_WL[mask]["e2"] / (1 + metacal_WL[mask]["m"]) /
    #        metacal_WL[mask]["R"],
    #     w=metacal_WL[mask]["weight"],
    #     dndz=dndz,
    # )
    #
    # del metacal_WL, metacal_WL_Z_6
    # gc.collect()
    # endregion

    # region Construct random catalogues
    randoms = []
    for random_path in os.listdir(os.path.join(_KiDS_data, "randoms")):
        path = os.path.join(_KiDS_data, "randoms", random_path)
        random = Random.from_random_catalogue(path)
        randoms.append(random)
    # endregion

    # region Patch center file
    patch_centers_savepath = (
        "/data1/jliu/SOM-with-kids-dwarf-galaxy/data/GGL/"
        "patch_centers_npatch{}.dat"
    )
    npatch = 100

    # cat = Catalog(
    #     ra=lens1.ra, ra_units="degrees",
    #     dec=lens1.dec, dec_units="degrees",
    #     npatch=npatch,
    # )
    # cat.write_patch_centers(patch_centers_savepath.format(npatch))
    # del cat
    # endregion

    fname = "dsigma_Lensbin{}_Sourcebin{}.csv"

    for i, (lens, min_rp, max_rp, nbins) in enumerate([
        # (lens1, 0.025, 15, 12),  # LensFit
        # (lens2, 0.040, 20, 14),
        (lens1, 0.0268, 16.07, 12), # METACALIB
        (lens2, 0.0373, 18.67, 14),
    ], start=1):
        dsigma = DSigma(
            lens=lens,
            source=source,
            randoms=randoms,
            n_rp_bins=nbins,
            min_rp=min_rp,
            max_rp=max_rp,
            var_method="jackknife",
            patch_centers=patch_centers_savepath.format(npatch),
            npatch=npatch,
        )
        dsigma.save(fname.format(
            i,
            "".join(map(str, tomo_bins)),
        ), save_dir=save_dir)
        del dsigma
        gc.collect()