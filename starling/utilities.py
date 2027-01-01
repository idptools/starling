#
# Core utilities for the package. This should not importa anything from within starling
# to avoid circular imports.
#

import contextlib
import gzip
import lzma
import os
import pickle
import platform
import warnings
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch

if TYPE_CHECKING:
    # only for type hints: importing Ensemble at runtime would be circular
    from starling.structure.ensemble import Ensemble

# code that allows access to the data directory
_ROOT = os.path.abspath(os.path.dirname(__file__))

# Plain-text file that records the metadata of ensembles whose .starling file
# was not written (generate(write_starling_file=False), starling --no-starling).
# One file per output directory, with one block per ensemble.
STARLING_INFO_FILENAME: Final[str] = "starling_info.txt"

# float32 matmul precision the diffusion model and VAE run at during inference
# (and training). "high" lets CUDA use TF32 tensor cores on Ampere and newer
# GPUs. STARLING's models have always been run this way, so keeping it keeps
# the distance maps sampled for a given seed identical to earlier releases.
# It is only ever applied around model code (see float32_matmul_precision), so
# anything else the caller runs stays at the caller's precision. SMACOF pins
# its own (starling.structure.coordinates.SMACOF_FLOAT32_MATMUL_PRECISION).
MODEL_FLOAT32_MATMUL_PRECISION: Final[str] = "high"

# Geometry of an ideal alpha-helix traced through its C-alpha atoms: each
# residue rises 1.5 A along the helix axis and turns 100 degrees about it (3.6
# residues per turn; Pauling, Corey & Branson (1951) PNAS 37:205), on a
# cylinder of radius 2.3 A (the C-alpha radius of an alpha-helix; Barlow &
# Thornton (1988) J. Mol. Biol. 201:601). These give C-alpha distances of 3.83,
# 5.43, 5.05 and 6.20 A between residues i and i+1, i+2, i+3 and i+4.
IDEAL_HELIX_RISE_PER_RESIDUE: Final[float] = 1.5
IDEAL_HELIX_ANGLE_PER_RESIDUE_DEG: Final[float] = 100.0
IDEAL_HELIX_RADIUS: Final[float] = 2.3


def get_data(path):
    return os.path.join(_ROOT, "data", path)


def fix_ref_to_home(input_path):
    """
    Function to fix the path to the home directory.

    Parameters
    ---------------
    path : str
        The path to fix.

    Returns
    ---------------
    str: The fixed path.
    """
    if input_path.startswith("~"):
        return os.path.expanduser(input_path)
    return input_path


def check_file_exists(input_path):
    """
    Function to check if a file exists.

    Parameters
    ---------------
    path : str
        The path to check.

    Returns
    ---------------
    bool: True if the file exists, False otherwise.
    """
    return os.path.exists(input_path) and os.path.isfile(input_path)


def remove_extension(input_path, verbose=True):
    """
    Function to remove the extension from a file.

    Parameters
    ---------------
    path : str
        The path to remove the extension from.

    verbose : str
        Define how noisy to be...

    Returns
    ---------------
    str
        The path with the extension removed.

    """
    new_filename = os.path.splitext(input_path)[0]

    # added this in so we don't silently edit away a filename with a period
    # that would be invisible...
    if verbose:
        if input_path != new_filename:
            print(
                f"Warning: removed file extension from input file name.\nWas: {input_path}\nNow: {new_filename}"
            )

    return new_filename


def parse_output_path(args):
    """
    Parse the output path from the command line arguments.

    Parameters
    ----------
    args : argparse.Namespace
        The command line arguments.

    Returns
    -------
    str
        The output path and filename without an extension.
    """

    # get the filename (+extension) if the input file, without
    # any path info
    input_filename = os.path.basename(args.input_file)

    # if no output is specified, use the current directory;
    # this is the default behavior
    if args.output == ".":
        outname = input_filename

    # if input was provided for the output
    else:
        # if we were passed a path
        if os.path.isdir(args.output):
            outname = os.path.join(args.output, input_filename)
        else:
            outname = args.output
    # remove the extension
    outname = os.path.splitext(outname)[0]

    return outname


def get_macOS_version():
    """
    Function to check the macOS version.

    Returns
    ---------------
    int
        Returns -1 or the major macOS version.

    """
    # get the macOS version
    macos_version = platform.mac_ver()[0]

    if len(macos_version) == 0:
        return -1
    else:
        try:
            return int(macos_version.split(".")[0])
        except ValueError:
            return -1


def check_device(use_device, default_device="gpu"):
    """
    Function to check the device was correctly set.

    Parameters
    ---------------
    use_device : str, torch.device or None
        Identifier for the device to be used for predictions.
        Possible inputs: None (use default_device, which by default picks
        the best available accelerator), 'cpu', 'mps', 'cuda', 'cuda:int', where the int corresponds to
        the index of a specific cuda-enabled GPU. If 'cuda' is specified and
        cuda.is_available() returns False, this will raise an Exception
        If 'mps' is specified and mps is not available, an exception will be raised.
        'gpu' is not accepted here (it is only a default_device option); pass
        None to auto-select a GPU.

    default_device : str
        The default device to use if device=None.
        If device=None and default_device != 'cpu' and default_device is
        not available, device_string will be returned as 'cpu'.
        Default is 'gpu'. This checks first for cuda and then for mps
        because STARLING is faster on both than it is on CPU, so we should
        use the fastest device available.
        Options are 'cpu' or 'gpu'

    Returns
    ---------------
    torch.device: A PyTorch device object representing the device to use.
    """

    # Helper function to get CUDA device string (e.g., 'cuda:0', 'cuda:1')
    def get_cuda_device(cuda_str):
        if cuda_str == "cuda":
            return torch.device("cuda")
        else:
            device_index = int(cuda_str.split(":")[1])
            num_devices = torch.cuda.device_count()
            if device_index >= num_devices:
                raise ValueError(
                    f"{cuda_str} specified, but only {num_devices} CUDA-enabled GPUs are available. "
                    f"Valid device indices are from 0 to {num_devices - 1}."
                )
            return torch.device(cuda_str)

    # If `use_device` is None, fall back to `default_device`
    if use_device is None:
        default_device = default_device.lower()
        if default_device == "cpu":
            return torch.device("cpu")
        elif default_device == "gpu":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        else:
            raise ValueError("Default device can only be set to 'cpu' or 'gpu'.")

    # if a device is passed as torch.device, change to string so we
    # can make lowercase str for handling different device types.
    if isinstance(use_device, torch.device):
        use_device = str(use_device)

    # Ensure `use_device` is a string
    if not isinstance(use_device, str):
        raise ValueError(
            "Device must be type torch.device or string, valid options are: 'cpu', 'mps', 'cuda', or 'cuda:int'."
        )

    # make lower case to make checks easier.
    use_device = use_device.lower()

    # Handle specific device strings
    if use_device == "cpu":
        return torch.device("cpu")

    elif use_device == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            raise ValueError(
                "MPS was specified, but MPS is not available. Make sure you're running on an Apple device with MPS support."
            )

    elif use_device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError(
                f"{use_device} was specified, but torch.cuda.is_available() returned False."
            )
        return get_cuda_device(use_device)

    else:
        raise ValueError(
            "Device must be 'cpu', 'mps', 'cuda', or 'cuda:int' (where int is a valid GPU index)."
        )

    # This should never be reached
    raise RuntimeError(
        "Unexpected state in the check_device function. Please raise an issue on GitHub."
    )


def _per_backend_matmul_settings() -> list[Any]:
    """
    Return the per-backend float32 matmul settings objects this PyTorch has.

    PyTorch 2.9 added per-backend settings (torch.backends.cuda.matmul and
    torch.backends.mkldnn.matmul, each with an ``fp32_precision`` attribute)
    alongside the legacy torch.set_float32_matmul_precision(). Older versions
    have neither, in which case the list is empty.

    Returns
    -------
    list
        The settings objects that expose ``fp32_precision``.
    """
    candidates = [
        torch.backends.cuda.matmul,
        getattr(torch.backends.mkldnn, "matmul", None),
    ]
    return [backend for backend in candidates if hasattr(backend, "fp32_precision")]


@contextlib.contextmanager
def float32_matmul_precision(precision: str) -> Iterator[None]:
    """
    Set PyTorch's float32 matmul precision for a block of code, then restore it.

    torch.set_float32_matmul_precision() changes a setting for the whole
    process. STARLING used to call it when its model modules were imported,
    which silently switched every float32 matmul the caller ran afterwards to
    TF32 (including SMACOF reconstruction, so structures rebuilt from saved
    distance maps in a fresh process came out different). This context manager
    confines the change to the code inside the ``with`` block (or the decorated
    function) and puts the caller's exact settings back on exit, including when
    an exception is raised.

    PyTorch >= 2.9 keeps the legacy setting and per-backend settings side by
    side, and the legacy getter raises a RuntimeError if a caller has set the
    two to disagree. So the precision is always set with the legacy API, which
    keeps both layers consistent inside the block, and on exit:

    * the legacy setting is restored, if the caller's could be read;
    * the per-backend settings are then restored on top. This is needed even
      when the legacy setting was restored, because the legacy setter writes
      the per-backend settings too (turning "none", meaning "inherit", into
      "ieee").

    The per-backend settings are the ones PyTorch uses to choose kernels, so
    the caller's numerics always come back exactly. The one thing that cannot
    be restored is a legacy setting that could not be read: a caller whose
    legacy getter raised before the block will find it reports ``precision``
    afterwards.

    Parameters
    ----------
    precision : str
        One of "highest", "high" or "medium", as accepted by
        torch.set_float32_matmul_precision(). "high" lets CUDA matmuls use TF32
        on Ampere and newer GPUs.

    Yields
    ------
    None
        Control returns to the ``with`` block with the precision applied.
    """
    try:
        previous_precision: str | None = torch.get_float32_matmul_precision()
    except RuntimeError:
        # the caller set the legacy and per-backend APIs to disagree, so
        # PyTorch will not report a single legacy value; only the per-backend
        # settings can (and need to) be restored
        previous_precision = None

    backends = _per_backend_matmul_settings()
    previous_backend_precisions = [backend.fp32_precision for backend in backends]

    torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        if previous_precision is not None:
            torch.set_float32_matmul_precision(previous_precision)
        for backend, previous_backend_precision in zip(backends, previous_backend_precisions):
            backend.fp32_precision = previous_backend_precision


@contextlib.contextmanager
def deterministic_cudnn() -> Iterator[None]:
    """
    Make cuDNN use deterministic algorithms for a block of code, then restore the setting.

    By default cuDNN may pick convolution algorithms (notably for the
    backward pass) that accumulate with atomics, so the same inputs give
    slightly different results from run to run. Constraint guidance
    backpropagates through the VAE decoder at every step, and 30 guided
    steps amplify those differences into distance maps that differed by up
    to 12 Angstroms between identically seeded runs. Deterministic
    algorithms made them identical at no measurable cost. Like
    float32_matmul_precision, this changes torch.backends.cudnn.deterministic
    only inside the block and puts the caller's value back on exit, including
    when an exception is raised.

    Yields
    ------
    None
        Control returns to the ``with`` block with deterministic cuDNN.
    """
    previous_setting = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    try:
        yield
    finally:
        torch.backends.cudnn.deterministic = previous_setting


def write_starling_ensemble(
    ensemble_object,
    filename,
    compress=False,
    reduce_precision=None,
    compression_algorithm="lzma",
    verbose=True,
):
    """
    Function to write the STARLING ensemble to a file in the STARLING
    format (.starling). This is actially just a dictionary with the
    amino acid sequence, the distance maps, and the SSProtein object
    if available.

    Parameters
    ---------------
    ensemble_object : starling.structure.Ensemble
        The STARLING ensemble object to save to a file.

    filename : str
        The filename to save the ensemble to; note this should
        not include a file extenison and if it does this will
        be removed

    compress : bool
        Whether to compress the file or not. Default is False.

    reduce_precision : bool
        Whether to round the distance maps to a single decimal point
        (0.1 Å) and cast them to float16 if possible. float16 cannot
        hold every 0.1 Å value at larger distances: the gap between
        adjacent float16 values is 0.0625 Å from 64 to 128 Å, 0.125 Å
        from 128 to 256 Å, 0.25 Å from 256 to 512 Å and 0.5 Å from
        512 to 1024 Å. Stored distances are therefore 0.1 Å-resolved
        only below 128 Å; above that the resolution is the float16
        gap, and each stored value can differ from the rounded one by
        up to half that gap.
        Default is None. Sets to False if compression is False,
        but True if compression is True.

    compression_algorithm : str
        The compression algorithm to use. Options are 'gzip' and 'lzma'.
        `lzma` gives better compression if reduce_precision is set to True,
        but actually 'gzip' is better if reduce_precision is False. 'lzma'
        is also slower than 'gzip'. Default is 'lzma'.

    verbose : bool
        Flag to define how noisy we should be
    """

    # set reduce_precision to mirror compress if not set
    if reduce_precision is None:
        reduce_precision = compress

    # build_the save dictionary
    save_dict = {
        "sequence": ensemble_object.sequence,
        "distance_maps": ensemble_object._Ensemble__distance_maps,
        "traj": ensemble_object._Ensemble__trajectory,
        "DEFAULT_ENCODER_WEIGHTS_PATH": ensemble_object.metadata[
            "DEFAULT_ENCODER_WEIGHTS_PATH"
        ],
        "DEFAULT_DDPM_WEIGHTS_PATH": ensemble_object.metadata[
            "DEFAULT_DDPM_WEIGHTS_PATH"
        ],
        "VERSION": ensemble_object.metadata["VERSION"],
        "DATE": ensemble_object.metadata["DATE"],
    }
    if ensemble_object.ionic_strength is not None:
        save_dict["IONIC_STRENGTH"] = ensemble_object.ionic_strength

    # if we wish to reduce the precision of the distance map to a single decimal point
    if reduce_precision:
        # run here so we catch warnings if they happen
        with warnings.catch_warnings(record=True) as w:
            # cast to float16 array and round to 1 decimal place
            tmp = np.round(ensemble_object._Ensemble__distance_maps, decimals=1).astype(
                "float16"
            )

            # check if a RuntimeWarning was raised
            for warning in w:
                # IF yes, then we actually don't cast because we can't do so faithfully
                if issubclass(warning.category, RuntimeWarning):
                    print(
                        "Warning: Could not reduce precision of distance maps to float16. Saving as float64."
                    )
                    tmp = np.round(ensemble_object._Ensemble__distance_maps, decimals=1)

        # update the save dictionary one way or another.
        save_dict["distance_maps"] = tmp

    # Remove the extension if it exists
    filename = remove_extension(filename, verbose=verbose)

    # add starling extension
    filename = filename + ".starling"

    # If we want to compress the file
    if compress:
        if compression_algorithm == "gzip":
            with gzip.open(filename + ".gzip", "wb") as file:
                pickle.dump(save_dict, file)

        elif compression_algorithm == "lzma":
            with lzma.open(filename + ".xz", "wb") as file:
                pickle.dump(save_dict, file)
        else:
            raise ValueError(
                f"Compression algorithm {compression_algorithm} is not supported. Supported algorithms are 'gzip' and 'lzma'."
            )

    else:
        with open(filename, "wb") as file:
            pickle.dump(save_dict, file)


def append_starling_info(
    ensemble_object: "Ensemble",
    sequence_name: str,
    output_directory: str | os.PathLike[str],
    structure_filenames: Sequence[str],
) -> str:
    """
    Add one ensemble's metadata to the starling_info.txt file in a directory.

    This is what gets written in place of a .starling file when only the
    structure files are wanted: everything a .starling file records apart
    from the distance maps and the structures themselves, so the structure
    files can still be traced back to the sequence, ionic strength, STARLING
    version, date and model weights that made them.

    The file is appended to, never overwritten, so a directory that collects
    ensembles from several runs keeps a block for each of them. Each block is
    a set of ``KEY : value`` lines followed by a blank line. Re-running under
    the same name adds a second block for that name; the one with the later
    DATE describes the structure files on disk.

    Parameters
    ----------
    ensemble_object : starling.structure.ensemble.Ensemble
        The ensemble whose metadata is recorded.
    sequence_name : str
        Name the ensemble's files were saved under.
    output_directory : str or os.PathLike
        Existing directory holding the structure files; starling_info.txt
        is written here.
    structure_filenames : sequence of str
        Names (not paths) of the structure files written for this ensemble.
        Must not be empty, because without a .starling file the structure
        files are the only copy of the ensemble.

    Returns
    -------
    str
        Path of the starling_info.txt file.

    Raises
    ------
    ValueError
        If ``structure_filenames`` is empty.
    """
    if len(structure_filenames) == 0:
        raise ValueError(
            f"No structure files were written for {sequence_name}, so there is nothing for "
            f"{STARLING_INFO_FILENAME} to describe."
        )

    # same fields, under the same names, as write_starling_ensemble() stores
    # (the ionic strength, in mM, is left out there too when it is unknown)
    fields: dict[str, str | int | float] = {
        "NAME": sequence_name,
        "SEQUENCE": ensemble_object.sequence,
        "NUMBER_OF_RESIDUES": len(ensemble_object.sequence),
        "NUMBER_OF_CONFORMATIONS": len(ensemble_object),
    }
    if ensemble_object.ionic_strength is not None:
        fields["IONIC_STRENGTH_MM"] = ensemble_object.ionic_strength
    for key in ("VERSION", "DATE", "DEFAULT_ENCODER_WEIGHTS_PATH", "DEFAULT_DDPM_WEIGHTS_PATH"):
        fields[key] = ensemble_object.metadata[key]
    fields["STRUCTURE_FILES"] = ", ".join(structure_filenames)

    key_width = max(len(key) for key in fields)
    info_path = os.path.join(output_directory, STARLING_INFO_FILENAME)
    with open(info_path, "a") as info_file:
        for key, value in fields.items():
            info_file.write(f"{key:<{key_width}} : {value}\n")
        info_file.write("\n")

    return info_path


def read_starling_ensemble(filename):
    """
    Function to read a STARLING ensemble from a file in the STARLING
    format (.starling) or a compressed starling file (.gzip, .xz).
    The .starling file is actially just a dictionary with the
    amino acid sequence, the distance maps, some metadata and the
    SSProtein object if available.

    Note this determines the file type based on the extension and
    will raise an error if the file is not a .starling file, a
    a .starling.gzip or .starling.xz file.

    Parameters
    ---------------
    filename : str
        The filename to read the ensemble from, including its
        extension, which must be .starling, .starling.gzip or
        .starling.xz.

    Returns
    ---------------
    dict
        The saved dictionary: the sequence, distance maps, trajectory
        (or None) and metadata.

    Raises
    ---------------
    ValueError
        If the extension is not one of the above or the file cannot be
        read.
    """

    if filename.endswith(".starling.gzip"):
        try:
            with gzip.open(filename, "rb") as file:
                return_dict = pickle.load(file)
        except Exception:
            raise ValueError(
                f"Could not read the file {filename}. Please check the path and try again."
            )

    elif filename.endswith(".starling.xz"):
        try:
            with lzma.open(filename, "rb") as file:
                return_dict = pickle.load(file)
        except Exception:
            raise ValueError(
                f"Could not read the file {filename}. Please check the path and try again."
            )

    elif filename.endswith(".starling"):
        try:
            with open(filename, "rb") as file:
                return_dict = pickle.load(file)
        except Exception:
            raise ValueError(
                f"Could not read the file {filename}. Please check the path and try again."
            )

    else:
        raise ValueError(
            f"File {filename} does not have the extension of .starling.gzip, .starling.xz or .starling."
        )

    # NOTE: We if the distance maps are float16, we cast them to float32
    if return_dict["distance_maps"].dtype == "float16":
        return_dict["distance_maps"] = return_dict["distance_maps"].astype("float32")

    return return_dict


def symmetrize_tensor_distance_maps(dist_maps: torch.Tensor) -> torch.Tensor:
    """Reflect the strict upper triangle across the last two axes.

    Accepts square maps with any batch dimensions. Returns a new tensor with
    zero diagonal, preserving device, dtype, and gradients; input is unchanged.
    """
    if dist_maps.ndim < 2 or dist_maps.shape[-2] != dist_maps.shape[-1]:
        raise ValueError("Distance maps must be square on their last two axes")
    upper = torch.triu(dist_maps, diagonal=1)
    return upper + upper.transpose(-1, -2)


def symmetrize_distance_maps(dist_maps):
    """
    Symmetrizes a stack of distance maps along an axis by reflecting the upper triangle
    onto the lower triangle and setting the diagonal values to zero.

    Note this modifies ``dist_maps`` in place (and returns the same array);
    pass a copy if the original maps are still needed.

    Parameters
    ----------
    dist_maps : np.ndarray
        A 3D NumPy array of shape (N, M, M), where N is the number of distance maps.
        Overwritten with the symmetrized maps.

    Returns
    -------
    np.ndarray
        A symmetrized stack of distance maps (the input array itself).
    """
    # Ensure input is a 3D array
    assert dist_maps.ndim == 3, "Input must be a 3D array of shape (N, M, M)."
    assert dist_maps.shape[1] == dist_maps.shape[2], "Each distance map must be square."

    # Create masks for the upper triangle
    M = dist_maps.shape[1]
    mask_upper_triangle = np.triu_indices(M, k=1)

    # Reflect the upper triangle onto the lower triangle
    dist_maps[:, mask_upper_triangle[1], mask_upper_triangle[0]] = dist_maps[
        :, mask_upper_triangle[0], mask_upper_triangle[1]
    ]

    # Set diagonal values to zero
    np.einsum("nii->ni", dist_maps)[:] = 0  # Efficient diagonal zeroing

    return dist_maps


def get_off_diagonals(
    distance_map, min_separation=1, max_separation=4, return_mean=False
):
    """
    Function to calculate the  the off-diagonal elements of a matrix.

    This is useful for error checking as we can KNOW the max distance between
    any pair of residues base on the contour length of the protein, allowing
    us to identify conformations that are simply impossible.

    Parameters
    ---------------
    distance_map : np.ndarray
        The distance map to check for errors.

    min_separation : int
        The minimum sequence separation to check across.

    max_separation : int
        The maxiumum sequence separation to check across.

    Returns
    ---------------
    np.ndarray
        All off-diagonal elements of the distance map from
        min_separation to max_separation away from the true
        diagonal.

    """

    # check we have a square...
    if distance_map.shape[0] != distance_map.shape[1]:
        raise ValueError("Input matrix must be square.")

    # get sequence length
    n = distance_map.shape[0]

    # build a single list with all the diagonal vals
    values = []
    for d in range(min_separation, max_separation + 1):
        values.extend(distance_map.diagonal(d))  # Upper diagonals
        values.extend(distance_map.diagonal(-d))  # Lower diagonals

    if return_mean:
        return np.mean(values)
    else:
        return np.array(values)


def check_distance_map_for_error(
    distance_map, min_separation=1, max_separation=None, max_bond_length=4.81
):
    """
    Check a distance map for physically impossible inter-residue distances.

    Two residues separated by ``|i - j|`` positions in the sequence are
    connected by ``|i - j|`` bonds, so the largest distance they can possibly
    be apart is ``|i - j| * max_bond_length`` (a fully extended chain). Any
    measured distance that exceeds this bound is physically impossible and
    flags the conformation as erroneous.

    Crucially, the bound is applied *per residue pair* using each pair's own
    sequence separation. A single global threshold (as used previously) either
    misses short-range errors -- a sequence-adjacent pair could be ~4 x too
    far apart without being caught -- or falsely flags valid long-range pairs.

    The bound is a hard physical maximum, so it never produces false positives
    (assuming no bond exceeds ``max_bond_length``). For large separations it
    becomes loose and therefore less sensitive, but it remains correct, which
    is why all pairs can safely be checked at once.

    Parameters
    ---------------
    distance_map : np.ndarray
        The ``(n, n)`` distance map to check for errors.

    min_separation : int
        The minimum sequence separation ``|i - j|`` to check across. Default
        is 1, which skips only the zero diagonal.

    max_separation : int or None
        The maximum sequence separation ``|i - j|`` to check across. If None
        (default) every pair of residues is checked.

    max_bond_length : float
        Maximum physical length of a single bond in Angstroms, including an
        error term. The Mpipi bond length is 3.81 A; the default of 4.81 A adds
        a +1 A per-bond error margin to minimise the risk of false positives.

    Returns
    ---------------
    bool
        Returns True if any residue pair is further apart than physically
        possible, and False otherwise.

    """

    if distance_map.shape[0] != distance_map.shape[1]:
        raise ValueError("Input matrix must be square.")

    if not np.isfinite(distance_map).all() or np.any(distance_map < 0):
        return True

    n = distance_map.shape[0]

    # sequence separation |i - j| for every residue pair
    sep = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))

    # maximum physically possible distance for each pair (fully extended chain)
    max_possible_dist = sep * max_bond_length

    # restrict to the requested separation window
    mask = sep >= min_separation
    if max_separation is not None:
        mask &= sep <= max_separation

    # flag if ANY in-window pair exceeds its own physical maximum
    return bool(np.any((distance_map > max_possible_dist) & mask))


def helix_coordinates(
    L: int,
    rise_per_res: float = IDEAL_HELIX_RISE_PER_RESIDUE,
    angle_per_res_deg: float = IDEAL_HELIX_ANGLE_PER_RESIDUE_DEG,
    radius: float = IDEAL_HELIX_RADIUS,
) -> np.ndarray:
    """
    Generate C-alpha coordinates for an ideal, right-handed alpha-helix.

    The helix runs along +z and turns counter-clockwise (looking down from
    +z) as it rises, which makes it right-handed for positive
    ``angle_per_res_deg``. The defaults are the alpha-helix geometry described
    next to IDEAL_HELIX_RISE_PER_RESIDUE.

    Parameters
    ----------
    L : int
        Number of residues.
    rise_per_res : float, optional
        Rise per residue along the helix axis in Angstroms. Default 1.5.
    angle_per_res_deg : float, optional
        Rotation per residue about the helix axis in degrees. Default 100.
    radius : float, optional
        Radius of the helix in Angstroms. Default 2.3.

    Returns
    -------
    np.ndarray
        Coordinates in Angstroms, shape (L, 3), float64.
    """
    angles = np.deg2rad(np.arange(L) * angle_per_res_deg)
    return np.stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.arange(L) * rise_per_res],
        axis=1,
    )


def helix_dm(
    L: int,
    rise_per_res: float = IDEAL_HELIX_RISE_PER_RESIDUE,
    angle_per_res_deg: float = IDEAL_HELIX_ANGLE_PER_RESIDUE_DEG,
    radius: float = IDEAL_HELIX_RADIUS,
) -> np.ndarray:
    """
    Generate an L x L C-alpha distance matrix for an alpha-helix made of L residues.

    This is the distance matrix of the coordinates helix_coordinates()
    returns for the same arguments.

    Parameters
    ----------
    L : int
        Number of residues.
    rise_per_res : float, optional
        Rise per residue along the helix axis in Angstroms. Default 1.5.
    angle_per_res_deg : float, optional
        Rotation per residue about the helix axis in degrees. Default 100.
    radius : float, optional
        Radius of the helix in Angstroms. Default 2.3.

    Returns
    -------
    np.ndarray
        Distance matrix in Angstroms, shape (L, L), float32.
    """
    coords = helix_coordinates(L, rise_per_res, angle_per_res_deg, radius)

    # Compute pairwise Euclidean distances
    diff = coords[:, None, :] - coords[None, :, :]  # (L, L, 3)
    return np.linalg.norm(diff, axis=-1).astype(np.float32)  # (L, L)
