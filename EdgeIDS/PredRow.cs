using Microsoft.ML.Data;

namespace EdgeIdsDotNet;

public sealed class PredRow
{
    [ColumnName("LabelText")]
    public string Label { get; set; } = "";

    [ColumnName("PredictedLabel")]
    public string PredictedLabel { get; set; } = "";
}



