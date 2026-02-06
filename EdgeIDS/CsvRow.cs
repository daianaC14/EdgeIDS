using Microsoft.ML.Data;

namespace EdgeIdsDotNet;

public class CsvRow
{
    // Attack label
    [LoadColumn(0)]
    public string Label { get; set; } = "";

    // Time
    [LoadColumn(1)]
    public float Time { get; set; }

    // Position
    [LoadColumn(2)]
    public float PosX { get; set; }
    [LoadColumn(3)]
    public float PosY { get; set; }
    [LoadColumn(4)]
    public float PosZ { get; set; }

    // Velocity
    [LoadColumn(5)]
    public float VelX { get; set; }
    [LoadColumn(6)]
    public float VelY { get; set; }
    [LoadColumn(7)]
    public float VelZ { get; set; }

    // Acceleration
    [LoadColumn(8)]
    public float AccelX { get; set; }
    [LoadColumn(9)]
    public float AccelY { get; set; }
    [LoadColumn(10)]
    public float AccelZ { get; set; }

    // Heading
    [LoadColumn(11)]
    public float Heading { get; set; }

    public static readonly string[] FeatureColumns =
    {
        nameof(Speed),
        nameof(AccelMag),
        nameof(PosDeltaX),
        nameof(PosDeltaY),
        nameof(PosDeltaZ),
        nameof(VelMag),
        nameof(Heading)
    };

    // Derived features (not in CSV) to be computed later
    public float Speed => (float)Math.Sqrt(VelX * VelX + VelY * VelY + VelZ * VelZ);
    public float AccelMag => (float)Math.Sqrt(AccelX * AccelX + AccelY * AccelY + AccelZ * AccelZ);

    // Change in position should be computed as previous – current during preprocessing
    public float PosDeltaX { get; set; }
    public float PosDeltaY { get; set; }
    public float PosDeltaZ { get; set; }

    // Velocity magnitude
    public float VelMag => Speed;
}


