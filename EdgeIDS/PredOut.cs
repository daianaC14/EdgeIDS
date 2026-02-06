using Microsoft.ML.Data;

namespace EdgeIdsDotNet;

public sealed class PredOut
{
    [ColumnName("PredictedLabel")]
    public string PredictedLabel { get; set; } = "";

    public float[] Score { get; set; } = Array.Empty<float>();
}

