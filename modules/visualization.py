import plotly.graph_objects as go

from modules.config import Config


# ==================================================
# COMMON PLOTLY CONFIGURATION
# ==================================================

def style_figure(figure, title):

    figure.update_layout(

        title={
            "text": title,
            "x": 0.04
        },

        template="plotly_white",

        paper_bgcolor="#F8F5EF",

        plot_bgcolor="#FFFFFF",

        font={
            "family": "Arial",
            "size": 13,
            "color": "#343A43"
        },

        margin={
            "l": 75,
            "r": 35,
            "t": 80,
            "b": 65
        },

        legend_title_text="",

        width=1050,

        height=550

    )

    return figure


# ==================================================
# DATASET VISUALIZATIONS
# ==================================================

def dataset_figures(data):

    classes = Config.TARGET_CLASSES

    colors = [

        Config.CLASS_COLORS[name]

        for name in classes

    ]

    counts = [

        data["class_counts"][name]

        for name in classes

    ]


    # 1. Target class donut chart

    distribution = go.Figure(

        go.Pie(

            labels=classes,

            values=counts,

            hole=0.62,

            marker={"colors": colors},

            textinfo="label+percent",

            sort=False

        )

    )

    distribution.add_annotation(

        text=f"{data['total_count']}<br>Images",

        x=0.5,

        y=0.5,

        showarrow=False,

        font={"size": 20}

    )


    # 2. Class frequency bar chart

    class_bar = go.Figure(

        go.Bar(

            x=classes,

            y=counts,

            marker_color=colors,

            text=counts,

            textposition="auto"

        )

    )

    class_bar.update_yaxes(
        title_text="Number of Images"
    )


    # 3. Original image dimensions

    dimensions = go.Figure()

    for class_name in classes:

        records = [

            record

            for record in data["records"]

            if record["class_name"] == class_name

        ]

        # Limit display size for large datasets
        interval = max(
            1,
            (len(records) + 1999) // 2000
        )

        records = records[::interval]

        dimensions.add_trace(

            go.Scatter(

                x=[r["width"] for r in records],

                y=[r["height"] for r in records],

                mode="markers",

                name=class_name,

                marker={

                    "color": Config.CLASS_COLORS[class_name],

                    "size": 7,

                    "opacity": 0.65

                }

            )

        )

    dimensions.update_xaxes(
        title_text="Image Width (Pixels)"
    )

    dimensions.update_yaxes(
        title_text="Image Height (Pixels)"
    )


    # 4. Image format distribution

    formats = go.Figure(

        go.Bar(

            x=list(data["format_counts"].keys()),

            y=list(data["format_counts"].values()),

            marker_color="#7964AF"

        )

    )

    formats.update_yaxes(
        title_text="Image Count"
    )


    return [
        ('class_distribution', 'Target Class Distribution', distribution),
        ('class_frequency', 'Tyre Condition Class Frequency', class_bar),
        ('image_dimensions', 'Original Image Dimensions (Sampled)', dimensions),
        ('image_formats', 'Dataset Image Format Distribution', formats)
    ]


# ==================================================
# IMAGE PREPROCESSING VISUALIZATIONS
# ==================================================

def preprocessing_figures(data):

    histogram = data["histogram"]

    intensity = go.Figure()

    intensity.add_trace(

        go.Scatter(

            x=histogram["bins"],

            y=histogram["original"],

            mode="lines",

            name="Original Image",

            line={
                "color": "#547DB7",
                "width": 2
            },

            fill="tozeroy"

        )

    )

    intensity.add_trace(

        go.Scatter(

            x=histogram["bins"],

            y=histogram["processed"],

            mode="lines",

            name="Processed Image",

            line={
                "color": "#B77A32",
                "width": 2
            }

        )

    )

    intensity.update_xaxes(
        title_text="Normalized RGB Intensity (0–1)"
    )

    intensity.update_yaxes(
        title_text="Relative Pixel Frequency"
    )


    class_counts = go.Figure(

        go.Bar(

            x=Config.TARGET_CLASSES,

            y=[

                data["class_counts"][name]

                for name in Config.TARGET_CLASSES

            ],

            marker_color=[

                Config.CLASS_COLORS[name]

                for name in Config.TARGET_CLASSES

            ]

        )

    )

    class_counts.update_yaxes(
        title_text="Processed Image Count"
    )

    return [

        ("pixel_intensity",
         "Original and Processed Pixel Distribution",
         intensity),

        ("processed_classes",
         "Processed Image Class Distribution",
         class_counts)

    ]


# ==================================================
# TRAIN-TEST SPLIT VISUALIZATIONS
# ==================================================

def split_figures(data):

    classes = Config.TARGET_CLASSES

    figure = go.Figure()

    figure.add_trace(

        go.Bar(

            name="Training Images",

            x=classes,

            y=[

                data["class_counts"][name]["train"]

                for name in classes

            ],

            marker_color="#547DB7"

        )

    )

    figure.add_trace(

        go.Bar(

            name="Testing Images",

            x=classes,

            y=[

                data["class_counts"][name]["test"]

                for name in classes

            ],

            marker_color="#B77A32"

        )

    )

    figure.update_layout(barmode="group")

    figure.update_yaxes(
        title_text="Image Count"
    )


    ratio = go.Figure(

        go.Pie(

            labels=["Training", "Testing"],

            values=[
                data["train_count"],
                data["test_count"]
            ],

            hole=0.6,

            marker={
                "colors": ["#547DB7", "#B77A32"]
            },

            textinfo="label+percent"

        )

    )

    return [

        ("split_distribution",
         "Class-Wise Train-Test Distribution",
         figure),

        ("split_ratio",
         "Actual Dataset Partition Ratio",
         ratio)

    ]


# ==================================================
# SMT FEATURE VISUALIZATIONS
# ==================================================

def feature_figures(data):

    # 1. SMT training loss

    loss = go.Figure(

        go.Scatter(

            x=list(
                range(1, len(data["loss_history"]) + 1)
            ),

            y=data["loss_history"],

            mode="lines+markers",

            line={
                "color": "#7964AF",
                "width": 3
            },

            name="Training Loss"

        )

    )

    loss.update_xaxes(title_text="Epoch")

    loss.update_yaxes(title_text="Cross-Entropy Loss")


    # 2. PCA feature representation

    pca = go.Figure()

    for class_name in Config.TARGET_CLASSES:

        for partition in ["train", "test"]:

            points = [

                point

                for point in data["pca_points"]

                if (

                    point["class_name"] == class_name

                    and point["partition"] == partition

                )

            ]

            if not points:
                continue

            pca.add_trace(

                go.Scatter(

                    x=[p["x"] for p in points],

                    y=[p["y"] for p in points],

                    mode="markers",

                    name=f"{class_name} / {partition}",

                    marker={

                        "color": Config.CLASS_COLORS[
                            class_name
                        ],

                        "symbol": (
                            "circle"
                            if partition == "train"
                            else "diamond-open"
                        ),

                        "size": 7,

                        "opacity": 0.75

                    }

                )

            )

    pca.update_xaxes(
        title_text="Principal Component 1"
    )

    pca.update_yaxes(
        title_text="Principal Component 2"
    )


    # 3. Feature statistics

    features = go.Figure(

        go.Bar(

            x=list(
                range(1, data["feature_dim"] + 1)
            ),

            y=data["feature_std"],

            marker_color="#7964AF"

        )

    )

    features.update_xaxes(
        title_text="Feature Dimension"
    )

    features.update_yaxes(
        title_text="Training Feature Standard Deviation"
    )

    return [

        ("smt_training_loss",
         "SMT Feature Extractor Training Loss",
         loss),

        ("feature_pca",
         "PCA Representation of SMT Features",
         pca),

        ("feature_variation",
         "SMT Feature Variation",
         features)

    ]


# ==================================================
# MODEL TRAINING VISUALIZATIONS
# ==================================================

def training_figures(data):

    successful = [

        model

        for model in data["models"]

        if model["status"] == "completed"

    ]

    if not successful:
        return []

    figure = go.Figure()

    metrics = [

        ("accuracy", "Accuracy", "#547DB7"),

        ("precision", "Macro Precision", "#B77A32"),

        ("recall", "Macro Recall", "#8795AD"),

        ("f1", "Macro F1-Score", "#7964AF")

    ]

    for key, label, color in metrics:

        figure.add_trace(

            go.Bar(

                name=label,

                x=[m["name"] for m in successful],

                y=[

                    m[key] * 100

                    for m in successful

                ],

                marker_color=color

            )

        )

    figure.update_layout(barmode="group")

    figure.update_yaxes(

        title_text="Score (%)",

        range=[0, 100]

    )

    output = [

        ("training_metrics",
         "Held-Out Classification Performance",
         figure)

    ]


    # Individual confusion matrices

    for model in successful:

        matrix = go.Figure(

            go.Heatmap(

                z=model["confusion_matrix"],

                x=Config.TARGET_CLASSES,

                y=Config.TARGET_CLASSES,

                colorscale="Blues",

                text=model["confusion_matrix"],

                texttemplate="%{text}"

            )

        )

        matrix.update_xaxes(
            title_text="Predicted Class"
        )

        matrix.update_yaxes(
            title_text="Actual Class",
            autorange="reversed"
        )

        output.append((

            f"confusion_{model['name']}",

            f"{model['name']} Confusion Matrix",

            matrix

        ))

        if model.get("roc"):
            roc = go.Figure()
            for name, curve in model["roc"].items():
                roc.add_trace(go.Scatter(x=curve["fpr"], y=curve["tpr"], mode="lines", name=f"{name} (AUC {curve['auc']:.3f})", line=dict(color=Config.CLASS_COLORS[name], width=3)))
            roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Chance", line=dict(color="#8795AD", dash="dash")))
            roc.update_xaxes(title_text="False positive rate", range=[0,1])
            roc.update_yaxes(title_text="True positive rate", range=[0,1])
            output.append((f"roc_{model['name']}", f"{model['name']} ROC curves (OvR, macro AUC {model['macro_auc']:.3f})", roc))
    return output


# ==================================================
# EXPORT STATIC PLOTLY IMAGES
# ==================================================

def export_stage_charts(stage, data):

    builders = {

        "dataset": dataset_figures,

        "preprocessing": preprocessing_figures,

        "train-test-split": split_figures,

        "feature-extraction": feature_figures,

        "model-training": training_figures

    }

    charts = []

    errors = []

    folder = (

        Config.PLOT_FOLDER

        / stage

        / data["run_id"]

    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        figures = builders[stage](data)

    except Exception as error:

        return [], [str(error)[:300]]


    for filename, title, figure in figures:

        try:

            figure = style_figure(
                figure,
                title
            )

            path = folder / f"{filename}.png"

            figure.write_image(

                str(path),

                width=1050,

                height=550,

                scale=1.5

            )

            relative_path = path.relative_to(
                Config.STATIC_FOLDER
            ).as_posix()

            charts.append({

                "title": title,

                "path": relative_path

            })


        except Exception as error:

            errors.append(

                f"{title}: {str(error)[:300]}"

            )

            # Avoid repeating the same export failure
            # for every remaining chart.
            break


    return charts, errors