/// All things true positive, false positive related.
/// ROC AUC, Average Precision, precision, recall, etc. m
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use std::f64;

fn combo_output(_: &[Field]) -> PolarsResult<Field> {
    let roc_auc = Field::new("roc_auc".into(), DataType::Float64);
    let precision = Field::new("precision".into(), DataType::Float64);
    let recall = Field::new("recall".into(), DataType::Float64);
    let f = Field::new("f".into(), DataType::Float64);
    let avg_precision = Field::new("avg_precision".into(), DataType::Float64);
    let v: Vec<Field> = vec![precision, recall, f, avg_precision, roc_auc];
    Ok(Field::new("".into(), DataType::Struct(v)))
}

fn tpr_fpr_output(_: &[Field]) -> PolarsResult<Field> {
    let threshold = Field::new("threshold".into(), DataType::Float64);
    let tpr = Field::new("tpr".into(), DataType::Float64);
    let fpr = Field::new("fpr".into(), DataType::Float64);
    let v: Vec<Field> = vec![threshold, tpr, fpr];
    Ok(Field::new("tpr_fpr".into(), DataType::Struct(v)))
}

// Build only the public curve fields; no precision/count arrays or DataFrame.
fn floating_roc_curve(predicted: &Series, actual: &Series) -> PolarsResult<Series> {
    check_score_inputs(predicted, actual)?;
    let scores = predicted.f64()?;
    let labels = actual.u32()?;
    let rows = || scores.into_no_null_iter().zip(labels.into_no_null_iter());
    let (mut thresholds, mut tpr, mut fpr) = (Vec::new(), Vec::new(), Vec::new());
    let (mut positive_removed, mut negative_removed) = (0, 0);
    let counts = super::roc_auc::for_each_bin(scores.len(), rows, |counts, bin| {
        thresholds.push(bin.score);
        tpr.push((counts.positives - positive_removed) as f64 / counts.positives as f64);
        fpr.push((counts.negatives - negative_removed) as f64 / counts.negatives as f64);
        positive_removed += bin.positives;
        negative_removed += bin.negatives;
    })
    .map_err(|e| PolarsError::ComputeError(e.into()))?;
    thresholds.push(f64::INFINITY);
    tpr.push(0.0);
    // With no negative class every FPR, including the terminal one, is NaN.
    fpr.push(0.0 / counts.negatives as f64);
    let height = thresholds.len();
    let fields = [
        Series::new("threshold".into(), thresholds),
        Series::new("tpr".into(), tpr),
        Series::new("fpr".into(), fpr),
    ];
    Ok(StructChunked::from_series("tpr_fpr".into(), height, fields.iter())?.into_series())
}

fn floating_binary_metrics(
    predicted: &Series,
    actual: &Series,
    threshold: f64,
) -> PolarsResult<Series> {
    check_score_inputs(predicted, actual)?;
    let predicted = predicted.cast(&DataType::Float64)?;
    let scores = predicted.f64()?;
    let labels = actual.u32()?;
    let rows = || scores.into_no_null_iter().zip(labels.into_no_null_iter());
    let metrics = super::roc_auc::binary_metrics(scores.len(), rows, threshold)
        .map_err(|e| PolarsError::ComputeError(e.into()))?;
    let fields = [
        Series::new("precision".into(), [metrics.precision]),
        Series::new("recall".into(), [metrics.recall]),
        Series::new("f".into(), [metrics.f]),
        Series::new("avg_precision".into(), [metrics.avg_precision]),
        Series::new("roc_auc".into(), [metrics.roc_auc]),
    ];
    Ok(StructChunked::from_series("metrics".into(), 1, fields.iter())?.into_series())
}

fn check_score_inputs(predicted: &Series, actual: &Series) -> PolarsResult<()> {
    // Checking for data quality issues
    if (actual.len() != predicted.len())
        || actual.is_empty()
        || predicted.is_empty()
        || (!predicted.dtype().is_primitive_numeric())
        || actual.has_nulls()
        || predicted.has_nulls()
    {
        return Err(PolarsError::ComputeError(
            "roc auc: input columns must be non-empty, equal length, numeric, and contain no null values"
            .into(),
        ));
    }

    Ok(())
}

fn tp_fp_frame(
    predicted: &Series,
    actual: &Series,
    positive_count: u32,
    as_ratio: bool,
) -> PolarsResult<DataFrame> {
    check_score_inputs(predicted, actual)?;
    // Retain exact integer grouping: converting integers to Float64 before
    // binning could merge distinct scores above 2**53 in combined metrics.
    let n = predicted.len() as u32;
    let df = df!(
        "threshold" => predicted,
        "actual" => actual
    )?
    .sort(["threshold"], Default::default())?;

    let groups = df.group_by_stable(["threshold"])?.select(["actual"]);
    let counts: Vec<u32> = groups.get_groups().iter().map(|g| g.len() as u32).collect();
    let mut grouped = groups.sum()?;
    grouped.rename("actual_sum", "pos".into())?;
    grouped.with_column(Series::new("cnt".into(), counts).into_column())?;
    let counts = grouped.column("cnt")?.u32()?;
    let positives = grouped.column("pos")?.u32()?;
    let mut tp = vec![0u32; grouped.height() + 1];
    let mut fp = vec![0u32; grouped.height() + 1];
    let mut precision = vec![0.0; grouped.height() + 1];
    let mut total = 0;
    let mut positive = 0;
    for i in (0..grouped.height()).rev() {
        total += counts.get(i).expect("non-null group count");
        positive += positives.get(i).unwrap_or(0);
        tp[i] = positive;
        fp[i] = total - positive;
        precision[i] = positive as f64 / total as f64;
    }
    let mut thresholds = grouped
        .column("threshold")?
        .cast(&DataType::Float64)?
        .as_materialized_series()
        .clone();
    thresholds.append(&Series::new("threshold".into(), [f64::INFINITY]))?;
    if as_ratio {
        let negatives = n - positive_count;
        let tpr: Vec<f64> = tp
            .iter()
            .map(|v| *v as f64 / positive_count as f64)
            .collect();
        let fpr: Vec<f64> = fp.iter().map(|v| *v as f64 / negatives as f64).collect();
        df!("threshold" => thresholds, "tpr" => tpr, "fpr" => fpr, "precision" => precision)
    } else {
        df!("threshold" => thresholds, "tp" => tp, "fp" => fp, "precision" => precision)
    }
}

#[polars_expr(output_type_func=combo_output)]
fn pl_combo_b(inputs: &[Series]) -> PolarsResult<Series> {
    // actual, when passed in, is always u32 (done in Python extension side)
    let actual = &inputs[0];
    let predicted = &inputs[1];
    // Threshold for precision and recall
    let threshold = inputs[2].f64()?;
    let threshold = threshold.get(0).unwrap_or(0.5);

    let positive_count = actual.sum::<u32>().unwrap_or(0);
    if positive_count == 0 {
        let fields = ["precision", "recall", "f", "avg_precision", "roc_auc"]
            .map(|name| Series::new(name.into(), [f64::NAN]));
        return Ok(StructChunked::from_series("metrics".into(), 1, fields.iter())?.into_series());
    }

    if predicted.dtype().is_float() {
        return floating_binary_metrics(predicted, actual, threshold);
    }
    let mut frame = tp_fp_frame(predicted, actual, positive_count, true)?;
    frame.rechunk_mut();

    let tpr = frame.drop_in_place("tpr").unwrap();
    let fpr = frame.drop_in_place("fpr").unwrap();

    let precision = frame.drop_in_place("precision").unwrap();
    let precision = precision.f64()?;
    let precision = precision.cont_slice().unwrap();

    let probs = frame.drop_in_place("threshold").unwrap();
    let probs = probs.f64()?;
    let probs = probs.cont_slice().unwrap();
    let index = match probs.binary_search_by(|x| x.partial_cmp(&threshold).unwrap()) {
        Ok(i) => i,
        Err(i) => i,
    };

    // ROC AUC
    let y = tpr.f64().unwrap();
    let x = fpr.f64().unwrap();

    let y = y.cont_slice()?; // Zero copy
    let x = x.cont_slice()?; // Zero copy

    let auc = -super::trapz::trapz(y, x);
    let auc: Series = Series::from_vec("roc_auc".into(), vec![auc]);

    // Average Precision
    let ap: f64 = -1.0
        * y.iter()
            .zip(y.iter().skip(1))
            .zip(precision)
            .fold(0., |acc, ((y, y_next), p)| (y_next - y).mul_add(*p, acc));
    let ap: Series = Series::from_vec("avg_precision".into(), vec![ap]);

    // Precision & Recall & F
    let recall = y[index];
    let precision = precision[index];
    let f: f64 = 2.0 * (precision * recall) / (precision + recall);
    let recall: Series = Series::from_vec("recall".into(), vec![recall]);
    let precision: Series = Series::from_vec("precision".into(), vec![precision]);
    let f: Series = Series::from_vec("f".into(), vec![f]);

    let out = StructChunked::from_series(
        "metrics".into(),
        1,
        [&precision, &recall, &f, &ap, &auc].into_iter(),
    )?;
    Ok(out.into_series())
}

#[polars_expr(output_type_func=tpr_fpr_output)]
fn pl_tpr_fpr(inputs: &[Series]) -> PolarsResult<Series> {
    // actual, when passed in, is always u32 (done in Python extension side)
    let actual = &inputs[0];
    let predicted = &inputs[1];
    let positive_cnt = actual.sum::<u32>().unwrap_or(0);

    if positive_cnt == 0 {
        let tpr = Series::from_vec("tpr".into(), vec![f64::NAN]);
        let fpr = Series::from_vec("fpr".into(), vec![f64::NAN]);
        let ca = StructChunked::from_columns(
            "tpr_fpr".into(),
            1,
            &[
                Series::new("threshold".into(), [f64::NAN]).into_column(),
                tpr.into_column(),
                fpr.into_column(),
            ],
        )?;
        Ok(ca.into_series())
    } else {
        // The public curve wrapper casts scores to Float64.
        floating_roc_curve(predicted, actual)
    }
}

fn binary_confusion_matrix(combined_series: &UInt32Chunked) -> [u32; 4] {
    // The combined_series is (lit(2) * col("y_true") + col("y_pred")).alias("y")
    // 0 is tn, 1 is fp, 2 is fn, 3 is tp
    // At Python side, actual and pred columns were turned into boolean first. So
    // no invalid indices will happen.
    let mut output = [0u32; 4];
    for i in combined_series.into_no_null_iter() {
        let j = i % 4; // to make this safe
        output[j as usize] += 1;
    }
    output
}

#[polars_expr(output_type=Float64)]
fn pl_mcc(inputs: &[Series]) -> PolarsResult<Series> {
    let combined_series = &inputs[0];
    let combined_series = combined_series.u32()?;
    let cm = binary_confusion_matrix(combined_series);

    let n00 = cm[0];
    let n01 = cm[1];
    let n10 = cm[2];
    let n11 = cm[3];

    let n1_ = (n11 + n10) as f64;
    let n_1 = (n11 + n01) as f64;
    let n0_ = (n01 + n00) as f64;
    let n_0 = (n10 + n00) as f64;

    let phi = ((n11 * n00) as f64 - (n10 * n01) as f64) / (n1_ * n_1 * n0_ * n_0).sqrt();
    Ok(Series::from_iter([phi]))
}

#[polars_expr(output_type=Float64)]
fn pl_roc_auc(inputs: &[Series]) -> PolarsResult<Series> {
    // actual, when passed in, is always u32 (done in Python extension side)
    let actual = &inputs[0];
    let predicted = &inputs[1];
    let positive_cnt = actual.sum::<u32>().unwrap_or(0);
    if positive_cnt == 0 {
        return Ok(Series::from_iter([f64::NAN]));
    }

    polars_ensure!(actual.len() == predicted.len() && !actual.has_nulls() && !predicted.has_nulls(),
        ComputeError: "roc auc: input columns must be equal length and contain no null values");
    let scores = predicted.f64()?;
    let labels = actual.u32()?;
    let rows = || scores.into_no_null_iter().zip(labels.into_no_null_iter());
    let auc =
        super::roc_auc::auc(scores.len(), rows).map_err(|e| PolarsError::ComputeError(e.into()))?;
    Ok(Series::new("roc_auc".into(), [auc]))
}

// bcm = binary confusion matrix
fn bcm_output(_: &[Field]) -> PolarsResult<Field> {
    let tp = Field::new("tp".into(), DataType::Float64);
    let fp = Field::new("fp".into(), DataType::Float64);
    let tn = Field::new("tn".into(), DataType::Float64);
    let fn_ = Field::new("fn".into(), DataType::Float64);

    let fpr = Field::new("fpr".into(), DataType::Float64);
    let fnr = Field::new("fnr".into(), DataType::Float64);
    let tnr = Field::new("tnr".into(), DataType::Float64);
    let prevalence = Field::new("prevalence".into(), DataType::Float64);
    let prevalence_threshold = Field::new("prevalence_threshold".into(), DataType::Float64);
    let tpr = Field::new("tpr".into(), DataType::Float64);
    let informedness = Field::new("informedness".into(), DataType::Float64);
    let precision = Field::new("precision".into(), DataType::Float64);
    let false_omission_rate = Field::new("false_omission_rate".into(), DataType::Float64);
    let plr = Field::new("plr".into(), DataType::Float64);
    let nlr = Field::new("nlr".into(), DataType::Float64);
    let acc = Field::new("acc".into(), DataType::Float64);
    let balanced_accuracy = Field::new("balanced_accuracy".into(), DataType::Float64);
    let f1 = Field::new("f1".into(), DataType::Float64);
    let folkes_mallows_index = Field::new("folkes_mallows_index".into(), DataType::Float64);
    let mcc = Field::new("mcc".into(), DataType::Float64);
    let threat_score = Field::new("threat_score".into(), DataType::Float64);
    let markedness = Field::new("markedness".into(), DataType::Float64);
    let fdr = Field::new("fdr".into(), DataType::Float64);
    let npv = Field::new("npv".into(), DataType::Float64);
    let dor = Field::new("dor".into(), DataType::Float64);

    Ok(Field::new(
        "confusion_matrix".into(),
        DataType::Struct(vec![
            tp,
            tn,
            fp,
            fn_,
            tpr,
            tnr,
            fpr,
            fnr,
            prevalence,
            prevalence_threshold,
            informedness,
            precision,
            false_omission_rate,
            plr,
            nlr,
            acc,
            balanced_accuracy,
            f1,
            folkes_mallows_index,
            mcc,
            threat_score,
            markedness,
            fdr,
            npv,
            dor,
        ]),
    ))
}

#[polars_expr(output_type_func=bcm_output)]
fn pl_binary_confusion_matrix(inputs: &[Series]) -> PolarsResult<Series> {
    // The combined_series is (lit(2) * col("y_true") + col("y_pred")).alias("y")
    // 0 is tn, 1 is fp, 2 is fn, 3 is tp
    let combined_series = inputs[0].u32()?;
    let confusion = binary_confusion_matrix(combined_series);
    let [tn, fp, fn_, tp] = confusion.map(|v| v as f64);
    let p = tp + fn_;
    let n = fp + tn;
    let tpr = tp / p;
    let fpr = fp / n;
    let precision = tp / (tp + fp);
    let false_omission_rate = fn_ / (fn_ + tn);
    let prevalence = p / (p + n);
    let threat_score = tp / (tp + fn_ + fp);
    let fnr = 1.0 - tpr;
    let tnr = 1.0 - fpr;
    let npv = 1.0 - false_omission_rate;
    let fdr = 1.0 - precision;
    let plr = tpr / fpr;
    let nlr = fnr / tnr;
    let values = [
        tp,
        tn,
        fp,
        fn_,
        tpr,
        tnr,
        fpr,
        fnr,
        prevalence,
        ((tpr * fpr).sqrt() - fpr) / (tpr - fpr),
        tpr + tnr - 1.0,
        precision,
        false_omission_rate,
        plr,
        nlr,
        (tp + tn) / (p + n),
        (tpr + tnr) / 2.0,
        2.0 * precision * tpr / (precision + tpr),
        (precision * tpr).sqrt(),
        (tpr * tnr * precision * npv).sqrt() - (fnr * fpr * false_omission_rate * fdr).sqrt(),
        threat_score,
        precision - false_omission_rate,
        fdr,
        npv,
        plr / nlr,
    ];
    let names = [
        "tp",
        "tn",
        "fp",
        "fn",
        "tpr",
        "tnr",
        "fpr",
        "fnr",
        "prevalence",
        "prevalence_threshold",
        "informedness",
        "precision",
        "false_omission_rate",
        "plr",
        "nlr",
        "acc",
        "balanced_accuracy",
        "f1",
        "folkes_mallows_index",
        "mcc",
        "threat_score",
        "markedness",
        "fdr",
        "npv",
        "dor",
    ];
    let fields: Vec<Series> = names
        .into_iter()
        .zip(values)
        .map(|(name, value)| Series::new(name.into(), [value]))
        .collect();
    Ok(StructChunked::from_series("confusion_matrix".into(), 1, fields.iter())?.into_series())
}
