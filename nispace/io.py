import os
import warnings
import json
import dill, pickle, blosc, gzip
from pathlib import Path
from joblib import Parallel, delayed
from .utils.utils import tqdm
import numpy as np
import pandas as pd

import nibabel as nib
from neuromaps import images 

import logging
lgr = logging.getLogger(__name__)
from .utils.utils import set_log, _restore_log_level, _align_parcel_columns
from .parcellate import Parcellater
from .core.constants import _SPACE_DEFAULT_VOL


def _unspecified_parc_space(source, data_space):
    """Space assumed for a custom parcellation passed without a parcellation space.

    Volumes are assumed to be in the data's space (so no MNI-to-MNI warp is triggered), or in
    `_SPACE_DEFAULT_VOL` if the data space is not a specific MNI space. Surfaces return None, so the space
    is inferred from the image (fsLR / fsaverage by vertex count).
    """
    from .transform import _resolve_space, _is_mni_space_name
    is_vol = isinstance(source, nib.Nifti1Image) or (
        isinstance(source, (str, Path)) and str(source).lower().endswith((".nii", ".nii.gz")))
    if not is_vol:
        return None
    specific = _resolve_space(data_space, strict=False) if _is_mni_space_name(data_space) else None
    return specific or _SPACE_DEFAULT_VOL


@_restore_log_level
def parcellate_data(data,
                    data_labels=None,
                    data_space=None,
                    parcellation=None,
                    parc_labels=None,
                    parc_space=None,
                    parc_hemi=None,
                    resampling_target="data",
                    background_value="auto",
                    report_background_parcels=False,
                    min_num_valid_datapoints=None,
                    min_fraction_valid_datapoints=None,
                    return_parc=False,
                    dtype=None,
                    n_proc=1,
                    verbose=True,
                    ignore_zero_division_warning=True):
    """
    Parcellates given imaging data using a specified parcellation.

    Parameters
    ----------
    data : list, dict, pd.DataFrame, pd.Series, or np.ndarray
        The imaging data to be parcellated. Lists/dicts are treated as paths or
        loaded nifti/gifti images (dict values become the data, dict keys become
        `data_labels`); DataFrames/Series/ndarrays are treated as already-parcellated
        data of shape (n_files, n_parcels). With `parc_labels` (or a Parcellation),
        DataFrame columns (Series index) are matched to the parcels by label, in any
        order; default integer columns 0..n-1 and ndarrays are read in parcellation order.
    data_labels : str or list, optional
        Labels for the input data (one per image or row). If not given, derived from file basenames (list
        input) or from the DataFrame/Series index/name (already-parcellated input).
    data_space : str, optional
        The space in which the input data is defined. If not given: volumes are MNI data
        with an unspecified template ("MNI152", as for ``NiSpace(data_space=None)``),
        surfaces are identified by their number of vertices.
    parcellation : str, os.PathLike, nib.Nifti1Image, nib.GiftiImage, tuple, or Parcellation
        The parcellation image or surfaces, where each region is identified by a
        unique integer ID. A :class:`~nispace.core.parcellation.Parcellation` object
        is also accepted; `parc_labels`/`parc_hemi`/`parc_space` are then taken from
        its active space unless explicitly overridden. Required (non-None) when
        `data` is a list/dict.
    parc_labels : list
        Labels for the parcellation regions, in the order of their image values.
    parc_space : str, optional
        The space in which the parcellation is defined. If not given: a volumetric
        parcellation is assumed to be in `data_space` (MNI152NLin6Asym if that is not a
        specific MNI space), a surface parcellation's space is identified by its number
        of vertices (as for ``NiSpace(parcellation=...)``).
    parc_hemi : str or list of str, optional
        Hemispheres to consider for parcellation, e.g., ["L", "R"]. A single GIfTI
        parcellation without `parc_hemi` is assumed to be the left hemisphere ('L').
    resampling_target : {'data', 'parcellation'}
        Specifies which image gives the final shape/size.
    background_value : float, list, set, array, 'auto', or False
        Value(s) to treat as background, or ``False`` to disable background
        exclusion entirely (background/zero is then treated as real data --
        never masked, never triggers the empty-mean-to-NaN path; NaN is
        still always excluded regardless of this parameter). Accepts:

        - ``'auto'`` (default): auto-detect from border voxels (volumetric)
          or medial wall median (surface), combined with exact ``0.0`` --
          equivalent to ``['auto', 0.0]``.
        - float (e.g. ``0.0``): exclude that specific value only.
        - list/set/array: any combination of floats and the ``'auto'``/
          ``None`` sentinel.
        - ``False``: disable background exclusion entirely.
    report_background_parcels : bool
        Whether to explicitly flag (and log) parcels whose raw data was
        entirely background -- every non-NaN raw voxel/vertex in the parcel
        matches `background_value`. Such parcels are already NaN via
        empty-mean aggregation regardless of this flag, so it only affects
        whether they're recorded/logged, not the returned values. Always a
        no-op when `background_value=False`, since in that mode
        `background_value` may label real, meaningful data (e.g. binary Y
        cluster-coverage maps, where an all-zero parcel is a genuine
        0%-overlap result, not missing background) that must never be
        flagged here. Default: False
    min_num_valid_datapoints : int, optional
        Minimum number of valid datapoints required per parcel.
    min_fraction_valid_datapoints : float, optional
        Minimum fraction of valid datapoints required per parcel.
    return_parc : bool, default False
        If True, also return the loaded parcellation image (nifti/gifti/tuple).
    dtype : data-type, optional
        Desired data type of the output.
    n_proc : int, default 1
        Number of processors to use for parallel processing (list/dict input only).
    verbose : bool, default True
        Whether to print progress/info messages.
    ignore_zero_division_warning : bool, default True
        Whether to suppress numpy's "invalid value encountered in divide" warning
        raised when a parcel's mean is computed from zero valid datapoints.

    Returns
    -------
    pd.DataFrame
        Parcellated data of shape (n_files, n_parcels).
    pd.DataFrame, nib.Nifti1Image or nib.GiftiImage or tuple
        If `return_parc=True`, also returns the loaded parcellation image.

    Raises
    ------
    TypeError
        If the input data type or the parcellation type is not recognized.
    ValueError
        If the resampling target is invalid, if a string parcellation is not a NIfTI or
        GIfTI file, if the number of `data_labels` or `parc_labels` does not match the
        data, or if the column labels of DataFrame/Series input are not the parcel labels.

    Notes
    -----
    This function handles different types of input data, including lists, DataFrames, Series, and ndarrays.
    It also manages different parcellation formats and resampling targets.
    """
    verbose = set_log(lgr, verbose)
    if isinstance(data_labels, str):
        data_labels = [data_labels]

    def _check_n_labels(labels, n, what, of):
        if labels is not None and len(labels) != n:
            lgr.critical_raise(f"Got {len(labels)} {what} for {n} {of}.", ValueError)

    # unpack Parcellation object into flat args (lazy import avoids circular dependency)
    from .core.parcellation import Parcellation
    parc_labels_generated = False
    if isinstance(parcellation, Parcellation):
        parc_labels_generated = (parc_labels is None
                                 and getattr(parcellation, "_labels_generated", False))
        # bilateral surface parcellating is not yet supported
        if getattr(parcellation, "_bilateral", False) and parcellation._space is not None:
            active_space = parcellation._space or ""
            if "mni" not in active_space.lower():
                raise NotImplementedError(
                    "Surface parcellating with a bilateral Parcellation is not yet supported. "
                    "Use an MNI space or fetch pre-parcellated data via fetch_reference(). # TODO"
                )
        parc_labels = parc_labels if parc_labels is not None else parcellation._labels
        # no active space but an explicit, registered parc_space: use that space's image
        if parcellation._space is None and parc_space in parcellation.spaces:
            if parc_space not in parcellation._hemi_dict:
                parcellation._fit_space(parc_space)
            parc_hemi = parc_hemi if parc_hemi is not None else parcellation._hemi_dict.get(parc_space)
            parcellation = parcellation.get_image(parc_space)
        else:
            parc_hemi   = parc_hemi   if parc_hemi   is not None else parcellation._hemi
            parc_space  = parc_space  if parc_space  is not None else parcellation._space
            # _image_obj requires an active space; if none is set (pre-parcellated data path),
            # set to None — list inputs will raise their own error, DataFrame inputs don't need it
            parcellation = parcellation._image_obj if parcellation._space is not None else None

    ## put data into list
    if isinstance(data, Path):
        data = str(data)
    if isinstance(data, (str, tuple, nib.Nifti1Image, nib.GiftiImage)):
        data = [data]
        
    ## case list
    if isinstance(data, (list, dict)):
        if isinstance(data, dict):
            lgr.info("Input type: dict, assuming (img_name, img) pairs for imaging data.")
            data_labels = list(data.keys()) if data_labels is None else data_labels
            data = list(data.values())
        else:
            lgr.info("Input type: list, assuming imaging data.")

        # no data space given: volumes are MNI data with an unspecified template (as for
        # NiSpace(data_space=None)), surfaces are identified by their number of vertices
        if data_space is None and len(data) > 0:
            first = data[0]
            if isinstance(first, nib.Nifti1Image) or (
                    isinstance(first, (str, Path))
                    and str(first).lower().endswith((".nii", ".nii.gz"))):
                data_space = "MNI152"
            else:
                from .nulls import _img_space_for_neuromaps
                data_space = _img_space_for_neuromaps(
                    tuple(images.load_gifti(f) for f in first) if isinstance(first, tuple)
                    else images.load_gifti(first))
            lgr.info(f"'data_space' not given, using '{data_space}'.")

        # load parcellation
        if parcellation is None:
            lgr.critical_raise("If input 'data' is list, 'parcellation' must not be None!",
                               TypeError)
        if isinstance(parcellation, Path):
            parcellation = str(parcellation)
        if isinstance(parcellation, str):
            if parcellation.endswith((".nii", ".nii.gz")):
                parcellation = images.load_nifti(parcellation)
            elif parcellation.endswith((".gii", ".gii.gz")):
                parcellation = images.load_gifti(parcellation)
            else:
                lgr.critical_raise(
                    f"'parcellation' is a string but not a NIfTI (.nii, .nii.gz) or GIfTI "
                    f"(.gii, .gii.gz) file: '{parcellation}'. Integrated parcellations are "
                    "loaded with nispace.datasets.fetch_parcellation().",
                    ValueError)
        elif isinstance(parcellation, nib.GiftiImage):
            parcellation = images.load_gifti(parcellation)
        elif isinstance(parcellation, nib.Nifti1Image):
            parcellation = images.load_nifti(parcellation)
        elif isinstance(parcellation, tuple) and len(parcellation) == 2:
            parcellation = (images.load_gifti(parcellation[0]),
                            images.load_gifti(parcellation[1]))
        else:
            lgr.critical_raise(
                f"'parcellation' of type {type(parcellation).__name__} not recognized: pass a "
                "file path, a Nifti1Image, a GiftiImage, a (left, right) tuple of GIfTIs, or a "
                "Parcellation.", TypeError)
        if isinstance(parcellation, nib.GiftiImage) and parc_hemi is None:
            lgr.warning("'parcellation' is a single GIfTI image but 'parc_hemi' is not given: "
                        "assuming the left hemisphere ('L').")
            parc_hemi = "L"
        # no space given: volumes are assumed to be in the data space, surfaces are identified by
        # their number of vertices (as for NiSpace(parcellation=...))
        if parc_space is None:
            from .nulls import _img_space_for_neuromaps
            parc_space = (_unspecified_parc_space(parcellation, data_space)
                          or _img_space_for_neuromaps(parcellation))
            lgr.info(f"'parc_space' not given, using '{parc_space}'.")

        # catch problems
        from .transform import _is_mni_space_name
        if _is_mni_space_name(data_space) & \
            (not _is_mni_space_name(parc_space)) & \
            (resampling_target=="data"):
                lgr.warning("Data in MNI space but parcellation in surface space and "
                            "'resampling_target' is 'data'! Cannot resample surface to MNI: "
                            "Setting 'resampling_target' to 'parcellation'.")
                resampling_target = "parcellation"
            
        # number of parcels
        if isinstance(parcellation, nib.Nifti1Image):
            parc_data = parcellation.get_fdata()
        elif isinstance(parcellation, nib.GiftiImage):
            parc_data = parcellation.darrays[0].data
        else:
            parc_data = np.concatenate([parcellation[0].darrays[0].data,
                                        parcellation[1].darrays[0].data])
        parc_idc = np.trim_zeros(np.unique(parc_data))    
        parc_n = len(parc_idc)
          
        # modified neuromaps parcellater: can deal with str, path, nifti, gifti, tuple
        # (full space names are passed on: the specific MNI space is used for volume-to-surface projections)
        parcellater = Parcellater(
            parcellation=parcellation,
            space=parc_space,
            resampling_target=resampling_target,
            hemi=parc_hemi
        ).fit()
        
        # data extraction function
        def extract_data(file):
            
            # apply parcellater
            kwargs = dict(
                data=file,
                space=data_space,
                hemi=parc_hemi,
                background_value=background_value,
                fill_dropped=True,
                report_background_parcels=report_background_parcels,
                min_num_valid_datapoints=min_num_valid_datapoints,
                min_fraction_valid_datapoints=min_fraction_valid_datapoints,
            )
            # apply parcellater
            if ignore_zero_division_warning:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", "invalid value encountered in divide", RuntimeWarning)
                    file_parc = parcellater.transform(**kwargs).squeeze()
            else:
                file_parc = parcellater.transform(**kwargs).squeeze()
                
            # return data and dropped parcels
            return (file_parc, parcellater._parc_idc_dropped, parcellater._parc_idc_bg, 
                    parcellater._parc_idc_excl)
        
        # extract data (in parallel)
        lgr.info(
            f"Background (bg) handling: background_value={background_value!r}"
            f"; reporting bg-only parcels: {report_background_parcels}"
        )
        lgr.info(f"Parcellating imaging data.")
    
        # run  
        data_parc_list = Parallel(n_jobs=n_proc)(
            delayed(extract_data)(f) for f in tqdm(
                data, desc=f"Parcellating ({n_proc} proc)", disable=not verbose)
        )
        # collect data
        data_parc = np.zeros((len(data), parc_n))
        nan_parcels = {"drop": set(), "bg": set(), "excl": set()}
        for i, par_out in enumerate(data_parc_list):
            data_parc[i, :] = par_out[0]
            nan_parcels["drop"].update(set(par_out[1]))
            nan_parcels["bg"].update(set(par_out[2]))
            nan_parcels["excl"].update(set(par_out[3]))
            
        # dropped parcels
        if len(nan_parcels["drop"]) > 0:
            lgr.warning(f"Combined across images, up to {len(nan_parcels['drop'])} parcel(s) were dropped "
                        "after resampling of the parcellation! Data was replaced with nan values."
                        "Try a coarser parcellation or set 'resampling_target' = 'parcellation' to "
                        f"avoid this behavior ({[int(i) for i in nan_parcels['drop']]}).")
            
        # background intensity parcels
        if report_background_parcels:
            lgr.info(f"Combined across images, {len(nan_parcels['bg'])} parcel(s) had only background "
                     f"intensity (already nan via empty-mean aggregation) "
                     f"({[int(i) for i in nan_parcels['bg']]}).")
        
        # below parcel threshold parcels
        if min_num_valid_datapoints or min_fraction_valid_datapoints:
            msg = (f"Combined across images, {len(nan_parcels['excl'])} parcels were dropped "
                   f"due to exclusion criteria: ")
            if min_num_valid_datapoints and min_fraction_valid_datapoints:
                msg += (f"min. n = {min_num_valid_datapoints} and "
                        f"{min_fraction_valid_datapoints * 100}% non-background datapoints.")
            elif min_num_valid_datapoints:
                msg += f"min. n = {min_num_valid_datapoints} non-background datapoints."
            elif min_fraction_valid_datapoints:
                msg += f"min. {min_fraction_valid_datapoints * 100}% non-background datapoints."
            msg += f" ({[int(i) for i in nan_parcels['excl']]})."
            lgr.info(msg)
                     
        # output dataframe
        if data_labels is None:
            try:
                if isinstance(data[0], tuple):
                    data_labels = [os.path.basename(f[0]).replace(".gii","").replace(".gz","") \
                        for f in data]
                else:
                    data_labels = [os.path.basename(f).replace(".nii","").replace(".gii","")
                                   .replace(".gz","") for f in data]
            except:
                data_labels = list(range(len(data)))
        _check_n_labels(data_labels, len(data), "data_labels", "images")
        _check_n_labels(parc_labels, parc_n, "parcel labels", "parcels in the parcellation image")
        df_parc = pd.DataFrame(
            data=data_parc, 
            index=data_labels,
            columns=parc_labels
        )
    
    ## case array
    elif isinstance(data, np.ndarray):
        lgr.info("Input type: ndarray, assuming parcellated data with shape "
                 "(n_files/subjects/etc, n_parcels).")
        if len(data.shape)==1:
            data = data[np.newaxis, :]
        _check_n_labels(data_labels, data.shape[0], "data_labels", "rows of 'data'")
        _check_n_labels(parc_labels, data.shape[1], "parcel labels", "columns of 'data'")
        df_parc = pd.DataFrame(
            data=data,
            index=data_labels,
            columns=parc_labels
        )
            
    ## case dataframe
    elif isinstance(data, pd.DataFrame):
        lgr.info("Input type: DataFrame, assuming parcellated data with shape "
                 "(n_files/subjects/etc, n_parcels).")
        _check_n_labels(data_labels, data.shape[0], "data_labels", "rows of 'data'")
        df_parc = pd.DataFrame(
            data=data.values,
            index=data_labels if data_labels is not None else data.index,
            columns=data.columns
        )
        if parc_labels is not None:
            df_parc = _align_parcel_columns(lgr, df_parc, parc_labels, "Parcellated data",
                                            labels_generated=parc_labels_generated)
    
    ## case series
    elif isinstance(data, pd.Series):
        lgr.info("Input type: Series, assuming parcellated data with shape (1, n_parcels).")
        _check_n_labels(data_labels, 1, "data_labels", "Series")
        df_parc = pd.DataFrame(
            data=data.values,
            index=data.index,
            columns=data_labels if data_labels is not None else [data.name],
        )
        df_parc = df_parc.T
        if parc_labels is not None:
            df_parc = _align_parcel_columns(lgr, df_parc, parc_labels, "Parcellated data",
                                            labels_generated=parc_labels_generated)
    
    ## case not defined
    else:
        lgr.critical_raise(f"Can't import from data with type {type(data)}!",
                           TypeError)
        
    ## check for nan's
    if df_parc.isnull().any(axis=None):
        lgr.warning("Parcellated data contains nan values!")
 
    ## return data array
    if return_parc:
        return df_parc.astype(dtype), parcellation
    else:
        return df_parc.astype(dtype)


def read_json(json_path):
    """
    Load a JSON file, or pass through a dict-like object as a dict.

    Parameters
    ----------
    json_path : str, os.PathLike, or dict-like
        Path to a JSON file, or an already-loaded dict-like object.

    Returns
    -------
    dict
    """
    if isinstance(json_path, (str, Path)):
        with open(json_path) as f:
            json_dict = json.load(f)
    else:
        try:
            json_dict = dict(json_path)
        except (TypeError, ValueError):
            lgr.critical_raise("Provide path to json-like file or dict-like object!", ValueError)
    return json_dict


def write_json(json_dict, json_path):
    """
    Write a dict to a JSON file (pretty-printed, indent=4).

    Parameters
    ----------
    json_dict : dict
        Dictionary to serialize.
    json_path : str or os.PathLike
        Destination file path.

    Returns
    -------
    Path
        The resolved destination path.
    """
    if isinstance(json_path, (str, Path)):
        json_path = Path(json_path)
        with open(json_path, "w") as f:
            json.dump(json_dict, f, indent=4)
    else:
        lgr.critical_raise(
            f"Provide path-like object for argument 'json_path', not {type(json_path)}!",
            ValueError
        )
    return json_path


def _load_as(path, ext):
    """Load the image file `path` as if it had extension `ext` (fully into memory),
    without touching the file: the format is read from a temporary copy."""
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / f"img{ext}"
        shutil.copyfile(path, tmp_path)
        if ext.startswith(".nii"):
            img = images.load_nifti(str(tmp_path))
            return nib.Nifti1Image(np.asanyarray(img.dataobj), img.affine, img.header)
        return images.load_gifti(str(tmp_path))  # GIfTI is read completely on load


def load_img(img, override_file_format=False):
    """
    Load one or more nifti/gifti images, passing through already-loaded objects.

    Parameters
    ----------
    img : str, os.PathLike, nib.Nifti1Image, nib.GiftiImage, list, or tuple
        A single image (path or loaded object), or a list/tuple of up to 2 such
        elements (e.g. left/right hemisphere gifti paths). Also accepts ``.curv``
        FreeSurfer morphometry files, wrapped into a `nib.GiftiImage`.
    override_file_format : {False, '.nii', '.nii.gz', '.gii', '.gii.gz'}, default False
        If given, load path inputs with an unrecognized extension as this format
        instead of raising (the file itself is not changed).

    Returns
    -------
    nib.Nifti1Image, nib.GiftiImage, or tuple
        A single loaded image, or a tuple of loaded images if `img` had 2 elements.

    Raises
    ------
    ValueError
        If `override_file_format` is invalid, an element's type/extension is
        unsupported, or `img` is not a path/list/tuple/image object.
    """
    # check override_file_format
    if override_file_format not in [False, ".nii", ".nii.gz", ".gii", ".gii.gz"]:
        raise ValueError("'override_file_format' must be False, '.nii', '.nii.gz', '.gii' or '.gii.gz'")
    # to tuple
    if isinstance(img, (str, Path, nib.Nifti1Image, nib.GiftiImage)):
        img = (img,)
    elif isinstance(img, list):
        img = tuple(img)
    elif isinstance(img, tuple):
        pass
    else:
        raise ValueError("Input must be path, list, tuple or image object")
    # load
    img_load = []
    for i in img:
        # if preloaded image, continue
        if isinstance(i, (nib.Nifti1Image, nib.GiftiImage)):
            pass
        # if string, load
        elif isinstance(i, (str, Path)):
            i = str(i)
            if i.endswith(".nii") or i.endswith(".nii.gz"):
                i = images.load_nifti(i)
            elif override_file_format in [".nii", ".nii.gz"]:
                i = _load_as(i, override_file_format)
            elif i.endswith(".gii") or i.endswith(".gii.gz"):
                i = images.load_gifti(i)
            elif override_file_format in [".gii", ".gii.gz"]:
                i = _load_as(i, override_file_format)
            elif i.endswith(".curv"):
                i = nib.GiftiImage(
                    darrays=[nib.gifti.GiftiDataArray(data=nib.freesurfer.read_morph_data(i))]
                )
            else:
                raise ValueError(f"File format of '{i}' not supported. Path must end with .nii(.gz) or .gii(.gz)")
        else:
            raise ValueError(f"Type {type(i)} not supported! Provide nifti, gifti or path to image file.")
        img_load.append(i)
    # return as tuple if two, or 
    return img_load[0] if len(img_load) == 1 else tuple(img_load)


def load_labels(labels, concat=True, header=None, index=None):
    """
    Load one or more label lists from paths, arrays, or Series.

    Parameters
    ----------
    labels : str, os.PathLike, list, np.ndarray, pd.Series, or tuple
        A single label source, or a tuple of up to 2 such elements (e.g. left/right
        hemisphere label files). list/ndarray/Series elements are passed through as
        plain lists; str/Path elements are read as the first column of a csv-like
        text file.
    concat : bool, default True
        If `labels` has 2 elements, whether to concatenate them into a single flat
        list (True) or return them as a 2-tuple (False).
    header : int, optional
        Row index to use as column header when reading a csv-like file; forwarded
        to ``pandas.read_csv``.
    index : int, optional
        Column index to use as the row index when reading a csv-like file;
        forwarded to ``pandas.read_csv``.

    Returns
    -------
    list or tuple
        A single flat list if `labels` had 1 element (or 2 with `concat=True`);
        otherwise a 2-tuple of lists.

    Raises
    ------
    ValueError
        If `labels` is not a path/list/ndarray/Series/tuple thereof, or a path
        element can't be read as a csv-like file.
    """
    # to tuple
    if isinstance(labels, (str, Path, list, np.ndarray, pd.Series)):
        labels = (labels,)
    elif isinstance(labels, tuple):
        pass
    else:
        raise ValueError("Input must be path, list, ndarray or Series")
    # load
    labels_load = []
    for l in labels:
        # return if array/list, to string if path
        if isinstance(l, (list, np.ndarray, pd.Series)):
            labels_load.append(list(l))
            continue
        elif isinstance(l, Path):
            l = str(l)
        # load 
        try:
            l = pd.read_csv(l, header=header, index_col=index).iloc[:,0].to_list()
        except:
            raise ValueError("File format not supported. Provide path to csv-like text file.")
        labels_load.append(l)
    # return as tuple if two, or list of one
    if len(labels_load) == 1:
        labels_load = labels_load[0]
    else:
        if concat:
            labels_load = labels_load[0] + labels_load[1]
        else:
            labels_load = tuple(labels_load)
    return labels_load


def load_distmat(distmat):
    """
    Load one or more distance matrices from paths, arrays, or DataFrames.

    Parameters
    ----------
    distmat : None, str, os.PathLike, np.ndarray, pd.DataFrame, list, or tuple
        A single distance matrix source, or a tuple of up to 2 such elements (e.g.
        left/right hemisphere matrices). ``None`` (or a tuple/list of all ``None``)
        is passed through unchanged. array/DataFrame elements are converted to
        plain ndarrays; str/Path elements are read as a headerless csv-like file.

    Returns
    -------
    np.ndarray, tuple, or None
        A single ndarray if `distmat` had 1 element; otherwise a 2-tuple of
        ndarrays. `None` is passed through unchanged.

    Raises
    ------
    ValueError
        If `distmat` is not a path/list/tuple/ndarray/DataFrame thereof, or a path
        element can't be read as a csv-like file.
    """
    # catch None content
    if distmat is None or (isinstance(distmat, tuple) and all([d is None for d in distmat])):
        return distmat
    # to tuple
    if isinstance(distmat, (str, Path, np.ndarray, pd.DataFrame)):
        distmat = (distmat,)
    elif isinstance(distmat, list):
        distmat = tuple(distmat)
    elif isinstance(distmat, tuple):
        pass
    else:
        raise ValueError("Input must be path, list, tuple, ndarray, or DataFrame")
    # load
    distmat_load = []
    for d in distmat:
        # return if array, to string if path
        if isinstance(d, (np.ndarray, pd.DataFrame)):
            distmat_load.append(np.array(d))
            continue
        elif isinstance(d, Path):
            d = str(d)
        # load 
        try:
            d = pd.read_csv(d, header=None, index_col=None).values
        except:
            raise ValueError("File format not supported. Provide path to csv-like text file.")
        distmat_load.append(d)
    # return as tuple if two, or as array if one 
    return distmat_load[0] if len(distmat_load) == 1 else tuple(distmat_load)


def load_spinmat(spinmat):
    """
    Load one or more spin-permutation index/weight arrays from paths or arrays.

    Parameters
    ----------
    spinmat : None, str, os.PathLike, np.ndarray, CornblathMatrix, list, or tuple
        A single spin matrix source, or a tuple of up to 2 such elements (e.g.
        left/right hemisphere spins). ``None`` (or a tuple/list of all ``None``) is
        passed through unchanged. ``.npz`` paths are read as a sparse Cornblath matrix
        (:class:`nispace.nulls.CornblathMatrix`) if written by its ``save()``, else via
        their ``"data"`` key; other array file paths are memory-mapped
        (``mmap_mode='c'``) rather than fully loaded into memory.

    Returns
    -------
    np.ndarray, CornblathMatrix, tuple, or None
        A single object if `spinmat` had 1 element; otherwise a 2-tuple.
        `None` is passed through unchanged.

    Raises
    ------
    ValueError
        If `spinmat` is not a path/ndarray/list/tuple thereof, or an element's type
        is unsupported.
    """
    if spinmat is None or (isinstance(spinmat, tuple) and all(s is None for s in spinmat)):
        return spinmat
    from .nulls import CornblathMatrix
    if isinstance(spinmat, (str, Path, np.ndarray, CornblathMatrix)):
        spinmat = (spinmat,)
    elif isinstance(spinmat, list):
        spinmat = tuple(spinmat)
    elif isinstance(spinmat, tuple):
        pass
    else:
        raise ValueError("Input must be path, ndarray, or list/tuple thereof")
    loaded = []
    for s in spinmat:
        if isinstance(s, (np.ndarray, CornblathMatrix)):
            loaded.append(s)
        elif isinstance(s, (str, Path)):
            p = Path(s)
            if p.suffix == ".npz":
                with np.load(p, allow_pickle=False) as f:
                    keys = set(f.files)
                    if {"format", "row_nnz"} <= keys:  # CornblathMatrix.save()
                        sparse_file = True
                    else:
                        sparse_file = False
                        arr = f["data"]
                if sparse_file:
                    loaded.append(CornblathMatrix.load(p))
                else:
                    loaded.append(arr)
            else:
                loaded.append(np.load(p, allow_pickle=False, mmap_mode='c'))
        else:
            raise ValueError(f"Unsupported spinmat element type: {type(s)}")
    return loaded[0] if len(loaded) == 1 else tuple(loaded)


def to_pickle(obj, filepath, use_dill=False):
    """
    Pickle, compress, and save to a file.

    Parameters
    ----------
    obj : object
        Any python object to be pickled.
    filepath : str or path-like
        File path destination; must end in ``.pkl``, ``.pkl.gz``, or ``.pkl.blosc``
        (determines the compression method used).
    use_dill : bool, default False
        Whether to pickle with ``dill`` instead of the standard ``pickle`` module
        (needed for objects `pickle` can't handle, e.g. local functions/lambdas).

    Raises
    ------
    ValueError
        If `filepath`'s extension is not one of the supported formats.
    """
    
    # use dill instead of pickle
    if use_dill:
        pkl = dill
    else:
        pkl = pickle
        
    # save
    filepath = os.fspath(filepath)
    if filepath.endswith(".pkl"):
        with open(filepath, "wb") as f:
            pkl.dump(obj, f)
    elif filepath.endswith(".pkl.gz"):
        with gzip.open(filepath, "wb") as f:
            pkl.dump(obj, f)
    elif filepath.endswith(".pkl.blosc"):
        arr = pkl.dumps(obj, -1)
        with open(filepath, "wb") as f:
            s = 0
            while s < len(arr):
                e = min(s + blosc.MAX_BUFFERSIZE, len(arr))
                carr = blosc.compress(arr[s:e], typesize=8)
                f.write(carr)
                s = e
    else:
        raise ValueError(f"Unsupported file extension of path: {filepath}")


def from_pickle(filepath, use_dill=False):
    """
    Unpickle a python object saved with :func:`to_pickle`.

    Parameters
    ----------
    filepath : str or path-like
        Path to a ``.pkl``, ``.pkl.gz``, or ``.pkl.blosc`` file (extension
        determines the decompression method used).
    use_dill : bool, default False
        Whether to unpickle with ``dill`` instead of the standard ``pickle``
        module; must match what was used to save the file.

    Returns
    -------
    object
        The unpickled python object.

    Raises
    ------
    ValueError
        If `filepath`'s extension is not one of the supported formats.
    """
    
    # use dill instead of pickle
    if use_dill:
        pkl = dill
    else:
        pkl = pickle
        
    # load
    filepath = os.fspath(filepath)
    if filepath.endswith(".pkl"):
        with open(filepath, "rb") as f:
            return pkl.load(f)
    elif filepath.endswith(".pkl.gz"):
        with gzip.open(filepath, "rb") as f:
            return pkl.load(f)
    elif filepath.endswith(".pkl.blosc"):
        arr = []
        buffsize = blosc.MAX_BUFFERSIZE
        with open(filepath, "rb") as f:
            while buffsize > 0:
                try:
                    carr = f.read(buffsize)
                except (OverflowError, MemoryError):
                    buffsize = buffsize // 2
                    continue

                if len(carr) == 0:
                    break
                arr.append(blosc.decompress(carr))

        if buffsize == 0:
            raise RuntimeError("Could not determine a buffer size.")

        return pkl.loads(b"".join(arr))
    else:
        raise ValueError(f"Unsupported file extension of path: {filepath}")
    
    
def read_msigdb_json(json_path):
    """
    Read MSigDB gene set JSON file and return a "clean" dictionary of gene sets as expected for
    collection files in NiSpace.
    MSigDB json files can be found at https://www.gsea-msigdb.org/gsea/msigdb/human/genesets.jsp
    after selecting a specific gene set.
    
    Parameters
    ----------
    json_path : str, os.PathLike
        Path to MSigDB gene set JSON file.
        
    Returns
    -------
    dict
        Dictionary of gene sets. Keys are gene set names, values are lists of gene symbols.
        Both keys and values are sorted alphabetically.
    """
    in_dict = read_json(json_path)
    gene_sets = sorted( in_dict.keys() )
    out_dict = {
        gene_set: sorted( in_dict[gene_set]["geneSymbols"] ) 
        for gene_set in gene_sets
    }
    return out_dict