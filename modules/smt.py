import uuid
import time

import numpy as np
import cv2

import torch
import torch.nn as nn

from torch.utils.data import (
    Dataset,
    DataLoader
)

from sklearn.decomposition import PCA

from modules.config import Config

from modules.dataset import (
    require_stage,
    save_stage,
    clear_from
)

from modules.preprocessing import load_normalized


# ==================================================
# SMT IMAGE DATASET
# ==================================================

class TyreImageDataset(Dataset):

    def __init__(self, records):

        self.records = records

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        image = load_normalized(record)

        # HWC to CHW tensor conversion

        image = np.ascontiguousarray(
            image.transpose(2, 0, 1)
        )

        tensor = torch.from_numpy(image).float()

        label = int(record["label"])

        return tensor, label


# ==================================================
# SPARSE MULTI-HEAD ATTENTION
# ==================================================

class SparseAttention(nn.Module):

    def __init__(self, dimension, heads, top_k):

        super().__init__()

        if dimension % heads != 0:

            raise ValueError(
                "Embedding dimension must be divisible "
                "by the number of attention heads."
            )

        self.heads = heads

        self.head_dim = dimension // heads

        self.top_k = top_k

        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(
            dimension,
            dimension * 3
        )

        self.output = nn.Linear(
            dimension,
            dimension
        )


    def forward(self, x):

        batch, tokens, dimension = x.shape

        # Generate Query, Key and Value matrices

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            batch,
            tokens,
            3,
            self.heads,
            self.head_dim
        )

        qkv = qkv.permute(
            2, 0, 3, 1, 4
        )

        query, key, value = qkv.unbind(0)


        # Calculate attention scores

        scores = (

            query @ key.transpose(-2, -1)

        ) * self.scale


        # Retain the strongest attention connections

        k = min(
            self.top_k,
            tokens
        )

        top_values, top_indices = torch.topk(
            scores,
            k=k,
            dim=-1
        )


        # Mask remaining attention connections

        sparse_scores = torch.full_like(
            scores,
            float("-inf")
        )

        sparse_scores = sparse_scores.scatter(
            -1,
            top_indices,
            top_values
        )


        # Normalize the selected scores

        attention = torch.softmax(
            sparse_scores,
            dim=-1
        )


        # Combine selected value representations

        output = attention @ value

        output = output.transpose(
            1, 2
        ).contiguous()

        output = output.reshape(
            batch,
            tokens,
            dimension
        )

        return self.output(output)


# ==================================================
# SPARSE MIXER TRANSFORMER BLOCK
# ==================================================

class SparseMixerBlock(nn.Module):

    def __init__(self, dimension, heads, top_k):

        super().__init__()

        self.norm1 = nn.LayerNorm(dimension)

        self.attention = SparseAttention(

            dimension,

            heads,

            top_k

        )

        self.norm2 = nn.LayerNorm(dimension)

        self.mixer = nn.Sequential(

            nn.Linear(
                dimension,
                dimension * 2
            ),

            nn.GELU(),

            nn.Dropout(0.1),

            nn.Linear(
                dimension * 2,
                dimension
            )

        )


    def forward(self, x):

        # Sparse attention mixing with residual connection

        x = x + self.attention(
            self.norm1(x)
        )

        # Channel feature mixing with residual connection

        x = x + self.mixer(
            self.norm2(x)
        )

        return x


# ==================================================
# SPARSE MIXER TRANSFORMER ARCHITECTURE
# ==================================================

class SparseMixerTransformer(nn.Module):

    def __init__(

        self,

        image_size=(224, 224),

        patch_size=16,

        embedding_dim=128,

        heads=4,

        layers=2,

        top_k=32,

        feature_dim=64,

        num_classes=3

    ):

        super().__init__()

        height, width = image_size

        if (

            height % patch_size != 0

            or width % patch_size != 0

        ):

            raise ValueError(
                "Image dimensions must be divisible "
                "by the patch size."
            )

        self.num_patches = (

            (height // patch_size)

            * (width // patch_size)

        )


        # Generate patch embeddings

        self.patch_embedding = nn.Conv2d(

            in_channels=3,

            out_channels=embedding_dim,

            kernel_size=patch_size,

            stride=patch_size

        )


        # Learnable positional embeddings

        self.position_embedding = nn.Parameter(

            torch.zeros(
                1,
                self.num_patches,
                embedding_dim
            )

        )

        nn.init.normal_(

            self.position_embedding,

            mean=0.0,

            std=0.02

        )


        # Sparse mixer transformer blocks

        self.blocks = nn.Sequential(

            *[

                SparseMixerBlock(

                    embedding_dim,

                    heads,

                    top_k

                )

                for _ in range(layers)

            ]

        )


        # Final feature representation

        self.normalization = nn.LayerNorm(
            embedding_dim
        )

        self.feature_projection = nn.Linear(
            embedding_dim,
            feature_dim
        )


        # Classification head used during SMT learning

        self.classifier = nn.Linear(
            feature_dim,
            num_classes
        )


    def forward_features(self, images):

        # Convert images into patch tokens

        tokens = self.patch_embedding(images)

        tokens = tokens.flatten(2)

        tokens = tokens.transpose(1, 2)


        # Add positional information

        tokens = tokens + self.position_embedding


        # Sparse feature mixing

        tokens = self.blocks(tokens)

        tokens = self.normalization(tokens)


        # Global average pooling

        pooled = tokens.mean(dim=1)


        # Generate final feature vectors

        features = self.feature_projection(pooled)

        return features


    def forward(self, images):

        features = self.forward_features(images)

        return self.classifier(features)


# ==================================================
# MODEL CONFIGURATION
# ==================================================

def get_smt_settings():

    return {

        "image_size": (

            Config.IMAGE_HEIGHT,

            Config.IMAGE_WIDTH

        ),

        "patch_size": Config.PATCH_SIZE,

        "embedding_dim": Config.EMBEDDING_DIM,

        "heads": Config.NUM_HEADS,

        "layers": Config.NUM_LAYERS,

        "top_k": Config.SPARSE_TOP_K,

        "feature_dim": Config.FEATURE_DIM,

        "num_classes": len(
            Config.TARGET_CLASSES
        )

    }


# ==================================================
# DATA LOADER
# ==================================================

def create_loader(
    records,
    batch_size,
    shuffle=False
):

    generator = torch.Generator()

    generator.manual_seed(
        Config.RANDOM_STATE
    )

    return DataLoader(

        TyreImageDataset(records),

        batch_size=batch_size,

        shuffle=shuffle,

        num_workers=0,

        generator=generator

    )


# ==================================================
# EXTRACT FEATURES FROM A DATA PARTITION
# ==================================================

def extract_partition(
    model,
    records,
    device,
    batch_size
):

    loader = create_loader(

        records,

        batch_size,

        shuffle=False

    )

    feature_batches = []

    label_batches = []

    model.eval()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            features = model.forward_features(
                images
            )

            feature_batches.append(

                features.cpu().numpy()

            )

            label_batches.append(

                labels.numpy()

            )

    features = np.concatenate(
        feature_batches,
        axis=0
    )

    labels = np.concatenate(
        label_batches,
        axis=0
    )

    return features, labels


# ==================================================
# TRAIN SMT AND EXTRACT DATASET FEATURES
# ==================================================

# Fixed, label-independent image descriptors. No fitting on test images.
# Use the identical function for cached training images and uploaded images.
def conventional_features(normalized, methods=("HOG", "LBP")):
    rgb = np.clip(np.rint(normalized * Config.NORMALIZATION_FACTOR), 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    output = {}
    if "HOG" in methods:
        # Standard 64x64 window, 16x16 blocks, 8x8 cells, 9 orientation bins.
        window = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
        output["HOG"] = hog.compute(window).reshape(-1).astype(np.float32)
    if "LBP" in methods:
        # Rotation-invariant uniform LBP, P=8, R=1; spatial 4x4 histograms.
        center = gray[1:-1, 1:-1]
        neighbors = [gray[:-2, :-2], gray[:-2, 1:-1], gray[:-2, 2:],
                     gray[1:-1, 2:], gray[2:, 2:], gray[2:, 1:-1],
                     gray[2:, :-2], gray[1:-1, :-2]]
        bits = np.stack([n >= center for n in neighbors], axis=0)
        transitions = np.count_nonzero(bits != np.roll(bits, 1, axis=0), axis=0)
        codes = np.where(transitions <= 2, bits.sum(axis=0), 9).astype(np.uint8)
        histograms = []
        for row in np.array_split(codes, 4, axis=0):
            for tile in np.array_split(row, 4, axis=1):
                hist = np.bincount(tile.ravel(), minlength=10).astype(np.float32)
                histograms.append(hist / max(1, hist.sum()))
        output["LBP"] = np.concatenate(histograms)
    return output


def conventional_partition(records):
    rows = {"HOG": [], "LBP": []}
    for record in records:
        features = conventional_features(load_normalized(record))
        for method in rows:
            rows[method].append(features[method])
    return {method: np.stack(values) for method, values in rows.items()}


def extract_features():

    split = require_stage("train-test-split")

    train_records = split["train_records"]

    test_records = split["test_records"]


    # Invalidate previous feature and model results

    clear_from("feature-extraction")


    # Initialize reproducible model weights

    torch.manual_seed(
        Config.RANDOM_STATE
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            Config.RANDOM_STATE
        )


    # Select CPU or CUDA GPU

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"

    )

    epochs = getattr(
        Config,
        "SMT_EPOCHS",
        5
    )

    batch_size = getattr(
        Config,
        "SMT_BATCH_SIZE",
        16
    )

    learning_rate = getattr(
        Config,
        "SMT_LEARNING_RATE",
        0.0003
    )

    if epochs < 1 or batch_size < 1:

        raise ValueError(
            "SMT epochs and batch size must be positive."
        )

    settings = get_smt_settings()

    model = SparseMixerTransformer(
        **settings
    ).to(device)


    # Training data only

    train_loader = create_loader(

        train_records,

        batch_size,

        shuffle=True

    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=learning_rate,

        weight_decay=0.0001

    )

    loss_history = []

    start_time = time.perf_counter()


    # ==============================================
    # SUPERVISED SMT TRAINING
    # ==============================================

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0

        sample_count = 0

        for images, labels in train_loader:

            images = images.to(device)

            labels = labels.to(
                device,
                dtype=torch.long
            )

            optimizer.zero_grad()

            predictions = model(images)

            loss = criterion(
                predictions,
                labels
            )

            if not torch.isfinite(loss):

                raise ValueError(
                    "Non-finite SMT training loss."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += (

                loss.item() * images.size(0)

            )

            sample_count += images.size(0)


        epoch_loss = total_loss / sample_count

        loss_history.append(
            float(epoch_loss)
        )

        print(

            f"SMT Epoch {epoch + 1}/{epochs} "
            f"| Loss: {epoch_loss:.6f}",

            flush=True

        )


    # ==============================================
    # EXTRACT TRAINING AND TESTING FEATURES
    # ==============================================

    X_train, y_train = extract_partition(

        model,

        train_records,

        device,

        batch_size

    )

    X_test, y_test = extract_partition(

        model,

        test_records,

        device,

        batch_size

    )

    if (

        not np.isfinite(X_train).all()

        or not np.isfinite(X_test).all()

    ):

        raise ValueError(
            "Invalid numerical features generated."
        )


    # ==============================================
    # SAVE LEARNED SMT WEIGHTS
    # ==============================================

    run_id = uuid.uuid4().hex

    model_directory = (
        Config.MODEL_FOLDER / run_id
    )

    model_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = (

        model_directory / "smt_model.pt"

    )

    model = model.cpu()

    torch.save(

        {

            "settings": settings,

            "state_dict": model.state_dict()

        },

        checkpoint_path

    )


    # ==============================================
    # SAVE EXTRACTED FEATURES
    # ==============================================

    feature_directory = (

        Config.FEATURE_FOLDER / run_id

    )

    feature_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_path = (

        feature_directory / "smt_features.npz"

    )

    print("Extracting conventional image descriptors...", flush=True)
    conventional_train = conventional_partition(train_records)
    conventional_test = conventional_partition(test_records)
    np.savez_compressed(

        feature_path,

        hog_train=conventional_train["HOG"],
        hog_test=conventional_test["HOG"],
        lbp_train=conventional_train["LBP"],
        lbp_test=conventional_test["LBP"],
        X_train=X_train,

        X_test=X_test,

        y_train=y_train,

        y_test=y_test,

        train_ids=np.asarray([
            record["id"]
            for record in train_records
        ]),

        test_ids=np.asarray([
            record["id"]
            for record in test_records
        ])

    )


    # ==============================================
    # PCA FEATURE VISUALIZATION
    # ==============================================

    # Fit PCA using training features only

    pca = PCA(
        n_components=2,
        random_state=Config.RANDOM_STATE
    )

    train_points = pca.fit_transform(X_train)

    test_points = pca.transform(X_test)

    pca_points = []

    for partition, points, records in [

        ("train", train_points, train_records),

        ("test", test_points, test_records)

    ]:

        # Limit chart display to approximately
        # 1000 representative points per partition

        interval = max(
            1,
            (len(records) + 999) // 1000
        )

        for index in range(
            0,
            len(records),
            interval
        ):

            point = points[index]

            record = records[index]

            pca_points.append({

                "x": float(point[0]),

                "y": float(point[1]),

                "class_name": record["class_name"],

                "partition": partition

            })


    elapsed = time.perf_counter() - start_time


    # ==============================================
    # SAVE SMT PROCESSING INFORMATION
    # ==============================================

    result = {

        "run_id": run_id,

        "split_run_id": split["run_id"],
        "feature_policy": Config.FEATURE_POLICY,
        "model_feature_methods": Config.MODEL_FEATURE_METHODS,
        "feature_dimensions": {"SMT": int(X_train.shape[1]),
                               **{k: int(v.shape[1]) for k,v in conventional_train.items()}},

        "device": str(device),

        "epochs": epochs,

        "batch_size": batch_size,

        "learning_rate": learning_rate,

        "train_count": len(X_train),

        "test_count": len(X_test),

        "feature_dim": int(X_train.shape[1]),

        "patch_count": model.num_patches,

        "embedding_dim": Config.EMBEDDING_DIM,

        "attention_heads": Config.NUM_HEADS,

        "sparse_top_k": Config.SPARSE_TOP_K,

        "transformer_layers": Config.NUM_LAYERS,

        "train_shape": list(X_train.shape),

        "test_shape": list(X_test.shape),

        "loss_history": loss_history,

        "feature_std": (

            X_train.std(axis=0).tolist()

        ),

        "pca_points": pca_points,

        "elapsed_seconds": round(elapsed, 3),

        "checkpoint": (

            checkpoint_path.relative_to(
                Config.MODEL_FOLDER
            ).as_posix()

        ),

        "feature_file": (

            feature_path.relative_to(
                Config.FEATURE_FOLDER
            ).as_posix()

        )

    }

    return save_stage(
        "feature-extraction",
        result
    )


# ==================================================
# LOAD SAVED SMT MODEL
# ==================================================

def load_smt_model(checkpoint_path, device="cpu"):

    checkpoint = torch.load(

        checkpoint_path,

        map_location=device,

        weights_only=True

    )

    model = SparseMixerTransformer(

        **checkpoint["settings"]

    )

    model.load_state_dict(

        checkpoint["state_dict"]

    )

    model.to(device)

    model.eval()

    return model