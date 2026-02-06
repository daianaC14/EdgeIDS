namespace EdgeIdsDotNet;

public sealed class FeatureRow
{
    public string Label { get; set; } = "";
    public string VehicleId { get; set; } = "";
    public float Time { get; set; }

    public float PosDelta { get; set; }
    public float MsgInterval { get; set; }
    public float SpeedMag { get; set; }
    public float AccelMag { get; set; }
    public float SpeedPosConsistency { get; set; }
    public float HeadingAlignment { get; set; } // radians, 0..pi

    public FeatureRow Clone() => (FeatureRow)MemberwiseClone();
}

