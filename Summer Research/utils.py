import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from astropy.io import fits

# =============================================================================
# VISUALIZATION / ANALYSIS
# =============================================================================


def imshow_tensor(tensor, scale: int = 1):
    from PIL import Image
    from torchvision.transforms.functional import to_pil_image

    img = to_pil_image(tensor.detach().cpu())
    if scale != 1:
        new_size = (int(img.width * scale), int(img.height * scale))
        img = img.resize(new_size, resample=Image.Resampling.NEAREST)
    return img


def analyze_data(data, axis=None, name=None):
    if isinstance(data, torch.Tensor):
        data = data.detach().cpu().numpy()

    if name is not None:
        print(name)

    print('Mean: ', np.mean(data, axis=axis))
    print('Median: ', np.median(data, axis=axis))
    print('St. Dev: ', np.std(data, axis=axis))

    print('Max: ', np.max(data, axis=axis))
    print('Min: ', np.min(data, axis=axis))

    print('Length: ', len(data))


def get_confusion_matrix(all_probs, labels, device):
    avg_probs = torch.mean(all_probs, dim=0)
    predictions = torch.argmax(avg_probs, dim=1)

    df = pd.DataFrame(
        {'predictions': predictions.tolist(), 'labels': labels.tolist()}
    )
    cm = pd.crosstab(
        df['labels'],
        df['predictions'],
        rownames=['Actual'],
        colnames=['Predicted'],
    )

    return cm


# =============================================================================
# TRAINING
# =============================================================================


def get_hyperparameters_optuna(trial, model, device):

    # optimizer and learning rate
    lr = trial.suggest_float('lr', 1e-5, 1e-1, log=True)
    optimizer_name = trial.suggest_categorical(
        'optimizer', ['Adam', 'SGD', 'AdamW']
    )

    kwargs = {'lr': lr}

    if optimizer_name == 'AdamW':
        kwargs['weight_decay'] = trial.suggest_float(
            'adamw_weight_decay', 1e-5, 1e-1, log=True
        )
    elif optimizer_name == 'SGD':
        kwargs['momentum'] = trial.suggest_float('sgd_momentum', 0.0, 0.99)

    optimizer = getattr(torch.optim, optimizer_name)(
        model.parameters(), **kwargs
    )

    # weights and loss function
    w1 = trial.suggest_float('w1', 1, 3)
    w2 = trial.suggest_float('w2', 1, 3)
    weights = torch.tensor([w1, w2]).to(device)
    loss_func = torch.torch.nn.CrossEntropyLoss(weight=weights)

    # batch size and loaders
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])

    return optimizer, loss_func, batch_size


def get_best_hyperparameters(
    model, lr, optimizer, w1, w2, batch_size, device, **kwargs
):

    # optimizer and learning rate
    optimizer_name = optimizer

    temp_kwargs = {'lr': lr}

    if optimizer_name == 'AdamW':
        temp_kwargs['weight_decay'] = kwargs['adamw_weight_decay']
    elif optimizer_name == 'SGD':
        temp_kwargs['momentum'] = kwargs['sgd_momentum']

    optimizer = getattr(torch.optim, optimizer_name)(
        model.parameters(), **temp_kwargs
    )

    # weights and loss function
    weights = torch.tensor([w1, w2]).to(device)
    loss_func = torch.nn.CrossEntropyLoss(weight=weights)

    return optimizer, loss_func, batch_size


def do_epoch(model, loader, loss_function, device, train=True, optimizer=None):
    if train:
        model.train()
    else:
        model.eval()

    running_loss = 0
    correct = 0
    all_outputs = torch.empty(0).to(device)

    for data, labels in loader:
        data, labels = data.to(device), labels.to(device)

        # zero gradients in training
        if train:
            optimizer.zero_grad()

        # get outputs and loss
        outputs = model(data)
        labels = labels.long()  # FOR CLASSIFICATION
        loss = loss_function(outputs, labels)

        # compute gradients and update weights in training
        # otherwise, compute loss and num correct
        if train:
            loss.backward()
            optimizer.step()

        all_outputs = torch.cat((all_outputs, outputs))
        predictions = torch.argmax(outputs, dim=1)
        correct += (predictions == labels).float().sum()
        running_loss += loss.item() * data.size(0)

    return running_loss, correct, all_outputs


def reset_weights(m):
    # source: https://github.com/christianversloot/machine-learning-articles/blob/main/how-to-use-k-fold-cross-validation-with-pytorch.md
    """
    Try resetting model weights to avoid
    weight leakage.
    """
    for layer in m.children():
        if hasattr(layer, 'reset_parameters'):
            print(f'Reset trainable parameters of layer = {layer}')
            layer.reset_parameters()


# =============================================================================
# PREPROCESSING
# =============================================================================


def preprocess_fc(table_dir, in_features, out_features, test=False):
    # loop through and read tables
    if test is True:
        df = pd.read_csv(next(table_dir.rglob('test.csv')), index_col=0)
    else:
        table_dfs = [
            pd.read_csv(table, index_col=0)
            for table in table_dir.rglob('*')
            if table.name != 'test.csv'
        ]
        # concat segmented dfs to train val sets
        df = pd.concat(table_dfs)

    # filter for chosen features
    df = df[in_features + out_features]
    df.dropna(inplace=True)
    # mask unbounded results
    fluxes = in_features[2:]
    df = df[~df[in_features].eq(-99).any(axis=1)]
    # replace negative fluxes with 0
    df[fluxes] = df[fluxes].clip(lower=0)

    inputs = torch.tensor(df[in_features].values)
    labels = torch.tensor(df['flag'].values)
    dataset = torch.utils.data.TensorDataset(inputs, labels)

    return dataset


def scale_fc_data(X_train, X_misc, save_path):
    import joblib
    from sklearn.preprocessing import RobustScaler

    X_train = X_train.clone()
    X_misc = X_misc.clone()

    scaler = RobustScaler()
    # errors =  [item.replace("F", "E") for item in fluxes]

    scaled_train = scaler.fit_transform(X_train)
    scaled_misc = scaler.transform(X_misc)

    joblib.dump(scaler, save_path)

    return scaled_train, scaled_misc


def preprocess_conv(
    cutout_dir,
    input_size,
    bands,
    scale_type,
    transform=None,
    aug_mult=None,
    seed=None,
    test=False,
):
    from torchvision.transforms import (
        InterpolationMode,
        Resize,
    )

    df = load_cutouts(cutout_dir)

    resize_transform = Resize(input_size, InterpolationMode.BILINEAR)
    df['images'] = df[bands].values.tolist()
    df['images'] = [
        resize_transform(torch.as_tensor(img)) for img in df['images']
    ]
    if test is True:
        data_df = df[df['TABLE'] == 'test']
    else:
        data_df = df[df['TABLE'] != 'test']

    X_data = torch.stack(data_df['images'].tolist())
    y_data = torch.tensor(data_df['FLAG'].tolist())
    X_data = torch.clamp(X_data, min=0)  # clip negatives
    X_data_scaled = scale_image_data(X_data, type=scale_type)  # scale data

    dataset = GalaxyDataset(
        images=X_data_scaled,
        labels=y_data,
        transform=transform,
        multiplier=aug_mult,
    )

    return dataset


def load_cutouts(cutout_dir) -> pd.DataFrame:
    "specific method to load my cutouts"

    cols = {'idx': [], 'images': [], 'header': []}

    for folder in cutout_dir.iterdir():
        if folder.is_dir():
            cols['idx'].append(folder.stem)

            temp_df = fits_df(folder)
            temp_df.sort_values(by='BAND')

            # load images
            temp_imgs = {}
            for _, row in temp_df.iterrows():
                hdul = fits.open(row['FILEPATH'])
                data = hdul[0].data.astype('float32')
                header = hdul[0].header
                temp_imgs[row['BAND']] = data
                hdul.close()
            cols['images'].append(temp_imgs)
            cols['header'].append(header)

    # turn dict into df and expand header columns
    df = pd.DataFrame(cols)
    to_expand = ['header', 'images']
    for col in to_expand:
        temp_df = pd.DataFrame(df[col].tolist(), index=df.index)
        df = df.join(temp_df)

    df.drop(columns=['header', 'BAND', 'images'], inplace=True)

    return df


def scale_image_data(data, type='tanh'):
    from torchvision.transforms import Normalize

    if type == 'log1p':
        data = torch.log1p(data)
    elif type == 'pytorch_normalize':
        scaler = Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        data = scaler(data)
    elif type == 'arcsinh':
        data = torch.asinh(data)
    elif type == 'tanh':
        data = torch.tanh(data)
    else:
        raise ValueError(f'{type} is not a valid scaling function')

    return data


def mask_other_sources(
    data, box_size=15, fwhm=3.0, nsigma=5, npixels=10, seed=None
):
    import warnings

    from astropy.convolution import convolve
    from astropy.stats import SigmaClip
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import SourceFinder, make_2dgaussian_kernel

    warnings.filterwarnings(
        'ignore',
        message='No sources were found.*',
        module=r'photutils\.segmentation\.detect',
    )

    """Detect sources, keep only the segment at the image center, and
    replace all other detected sources with background noise.

    Parameters
    ----------
    data : 2D ndarray
        The cutout image.
    box_size : int
        Background2D mesh size (pixels). Should be smaller than the cutout.
    fwhm : float
        FWHM (pixels) of the Gaussian smoothing kernel used for detection.
    nsigma : float
        Detection threshold in units of background RMS.
    npixels : int
        Minimum number of connected pixels for a detection.

    Returns
    -------
    cleaned : 2D ndarray
        Image with all non-central sources replaced by background noise.
    segment_map : SegmentationImage or None
        Final segmentation map (None if no sources were detected).
    central_label : int or None
        Label of the segment identified as the central/target galaxy.
    """

    # 1. Estimate background and background RMS
    box_size = min(box_size, min(data.shape) // 3)
    bkg = Background2D(
        data,
        box_size,
        filter_size=(3, 3),
        sigma_clip=SigmaClip(sigma=3.0),
        bkg_estimator=MedianBackground(),
    )
    data_sub = data - bkg.background

    # 2. Convolve for detection
    kernel = make_2dgaussian_kernel(fwhm, size=5)
    convolved = convolve(data_sub, kernel)

    # 3. Detect+deblend sources
    threshold = nsigma * bkg.background_rms
    finder = SourceFinder(n_pixels=npixels, progress_bar=False)
    segment_map = finder(convolved, threshold)

    cleaned = data.copy()
    central_label = None

    if segment_map is not None:
        # 4. Identify the segment covering the center target
        cy, cx = data.shape[0] // 2, data.shape[1] // 2
        central_label = segment_map.data[cy, cx]
        # if the exact center is background (0), pick the segment closest to the center
        if central_label == 0 and segment_map.n_labels > 0:
            from photutils.segmentation import SourceCatalog

            cat = SourceCatalog(data_sub, segment_map, convolved_data=convolved)
            dist = np.hypot(cat.x_centroid - cx, cat.y_centroid - cy)
            central_label = cat.labels[np.argmin(dist)]
        # 5. Build noise
        rng = np.random.default_rng(seed)
        noise = rng.normal(loc=bkg.background, scale=bkg.background_rms)
        # 6. Replace every pixel that is not the central target
        other_mask = (segment_map.data != 0) & (
            segment_map.data != central_label
        )
        cleaned[other_mask] = noise[other_mask]

    return cleaned, segment_map, central_label


def masked_ratio(img1, img2):
    from astropy.stats import sigma_clipped_stats

    # Divide two images, keeping only pixels where both bands exceed a flux threshold.
    _, _, thresh1 = sigma_clipped_stats(img1)
    _, _, thresh2 = sigma_clipped_stats(img2)
    good = (img1 > thresh1) & (img2 > thresh2)
    ratio = np.full_like(img1, 0)
    np.divide(img1, img2, out=ratio, where=good)
    return ratio


def clip_extremes(image, sigma=5):
    from astropy.stats import sigma_clip

    # Sigma-clip residual outliers
    clipped = sigma_clip(image, sigma=sigma, maxiters=5, masked=True)
    result = image.copy()
    result[clipped.mask] = 0
    return result


# =============================================================================
# MODELS
# =============================================================================


def fc_model_optimized(n_layers, in_features, out_features, **kwargs):
    # We optimize the number of layers, hidden untis and dropout ratio in each layer.
    layers = []

    n_units = [kwargs[f'n_units_l{layer}'] for layer in range(n_layers)]
    dropout = [kwargs[f'dropout_l{layer}'] for layer in range(n_layers)]

    n_in = len(in_features)
    for i in range(n_layers):
        n_out = n_units[i]
        layers.append(torch.nn.Linear(n_in, n_out, bias=False))
        layers.append(torch.nn.BatchNorm1d(n_out))
        layers.append(torch.nn.ReLU())
        p = dropout[i]
        layers.append(torch.nn.Dropout(p))

        n_in = n_out
    layers.append(torch.nn.Linear(n_in, 2 * len(out_features)))

    return torch.nn.Sequential(*layers)


def conv_model_optimized(
    n_conv, n_fc, out_features, bands, image_size, **kwargs
):

    conv_channels = [
        kwargs[f'n_channels_conv{layer}'] for layer in range(n_conv)
    ]
    conv_ksizes = [
        kwargs[f'kernel_size_conv{layer}'] for layer in range(n_conv)
    ]
    conv_paddings = [kwargs[f'padding_conv{layer}'] for layer in range(n_conv)]
    conv_dropouts = [kwargs[f'dropout_conv{layer}'] for layer in range(n_conv)]

    fc_units = [kwargs[f'n_units_fc{layer}'] for layer in range(n_fc)]
    fc_dropouts = [kwargs[f'dropout_fc{layer}'] for layer in range(n_fc)]

    layers = []

    # build conv layers
    in_channels = len(bands)

    for i in range(n_conv):
        out_channels = conv_channels[i]
        ksize = conv_ksizes[i]
        pad = conv_paddings[i]
        dropout = conv_dropouts[i]

        layers.extend(
            (
                torch.nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=ksize,
                    padding=pad,
                    bias=False,
                ),
                torch.nn.BatchNorm2d(out_channels),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
            )
        )

        image_size = image_size - ksize + (2 * pad) + 1
        in_channels = out_channels

    flattened_features = in_channels * (image_size**2)
    layers.append(torch.nn.Flatten())

    # build fc layers
    in_features = flattened_features
    for i in range(n_fc):
        out_nodes = fc_units[i]
        dropout = fc_dropouts[i]

        layers.extend(
            (
                torch.nn.Linear(in_features, out_nodes, bias=False),
                torch.nn.BatchNorm1d(out_nodes),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
            )
        )

        in_features = out_nodes

    layers.append(torch.nn.Linear(in_features, 2 * len(out_features)))

    return torch.nn.Sequential(*layers)


# =============================================================================
# LOGGING
# =============================================================================


class RunLogger:
    def __init__(self, filepath: Path):
        """_summary_

        Args:
            filepath (Path): _description_
        """
        self.filepath = filepath
        if not os.path.exists(self.filepath):
            with open(self.filepath, 'w') as f:
                json.dump([], f)

    def log_run(self, logged_params):
        # load existing log
        with open(self.filepath) as f:
            data = json.load(f)

        # update and save
        data.append(logged_params)  # add to log
        with open(self.filepath, 'w') as f:
            json.dump(data, f, indent=4)


def get_logs(log_path):
    logdf = pd.read_json(log_path)
    logdf = logdf[logdf['comment'] != 'test seed']
    logdf.dropna(subset='N_folds', inplace=True)
    logdf = logdf.sort_values(by='accuracy', ascending=False).head()

    return logdf


# =============================================================================
# MISC
# =============================================================================


class EarlyStopper:
    def __init__(self, patience=20, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def fits_df(folder_dir):
    """
    Reads the headers of all fits files in folder_dir, and puts
    them into a DataFrame
    Parameters:
        folder_dir: directory with fits images
    Returns:
        pandas DataFrame with fits image file paths and header values
    """
    imgs = list(folder_dir.glob('*.fits'))
    headers = []

    for img_path in imgs:
        header = dict(fits.getheader(img_path))
        header['FILEPATH'] = img_path
        header['FILENAME'] = img_path.name
        headers.append(header)

    return pd.DataFrame(headers)


class GalaxyDataset(torch.utils.data.Dataset):
    """Dataset of preprocessed galaxy images"""

    def __init__(
        self,
        images,
        labels,
        transform=None,
        save_path=None,
        load_path=None,
        multiplier=None,
        transform_on_get=False,
    ):

        self.transform = transform
        self.multiplier = multiplier
        self.transform_on_get = transform_on_get

        # will load dataset saved at given path
        if load_path and Path(load_path).exists():
            cache = torch.load(load_path, weights_only=False)
            self.images = cache['images']
            self.labels = cache['labels']
        elif load_path is None:
            all_images = [images]
            all_labels = [labels]
            if multiplier:
                for _ in range(multiplier - 1):
                    batch_images = (
                        torch.stack([transform(img) for img in images])
                        if not transform_on_get
                        else [images]
                    )
                    all_images.append(batch_images)
                    all_labels.append(labels)
            self.images = torch.cat(all_images, dim=0)
            self.labels = torch.cat(all_labels, dim=0)
        else:
            raise FileNotFoundError(f'no file named: {load_path} found')

        # saves dataset to given path
        if save_path:
            torch.save(
                {
                    'images': self.images,
                    'labels': self.labels,
                },
                save_path,
            )

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.transform and self.transform_on_get:
            img = self.transform(img)

        return img, self.labels[idx]

    def __len__(self):
        return len(self.images)


def set_seeds(SEED: int) -> None:
    """set random seeds for pytorch training

    Args:
        SEED (int): the random seed to be set
    """
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
