namespace EdgeIdsDotNet;

public sealed class RawRow
{
    public string VehicleId { get; set; } = "";
    public float Time { get; set; }
    public string Label { get; set; } = "";

    // Clean signals
    public float PosX { get; set; }
    public float PosY { get; set; }
    public float SpdX { get; set; }
    public float SpdY { get; set; }
    public float AclX { get; set; }
    public float AclY { get; set; }
    public float HedX { get; set; }
    public float HedY { get; set; }

    // Noisy signals
    public float PosNX { get; set; }
    public float PosNY { get; set; }
    public float SpdNX { get; set; }
    public float SpdNY { get; set; }
    public float AclNX { get; set; }
    public float AclNY { get; set; }
    public float HedNX { get; set; }
    public float HedNY { get; set; }

    public string AttackBinary { get; set; } = "";
}


