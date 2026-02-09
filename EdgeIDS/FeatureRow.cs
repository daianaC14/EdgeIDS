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
    public float HeadingAlignment { get; set; }

    public float PosX { get; set; }
    public float PosY { get; set; }
    public float SpdX { get; set; }
    public float SpdY { get; set; }
    public float AclX { get; set; }
    public float AclY { get; set; }
    public float HedX { get; set; }
    public float HedY { get; set; }

    public float PosResX { get; set; }
    public float PosResY { get; set; }
    public float SpdResX { get; set; }
    public float SpdResY { get; set; }
    public float AclResX { get; set; }
    public float AclResY { get; set; }
    public float HedResX { get; set; }
    public float HedResY { get; set; }

    public FeatureRow Clone() => (FeatureRow)MemberwiseClone();
}


