namespace EdgeIdsDotNet;

public sealed class RawRow
{
    public string VehicleId { get; set; } = "";
    public float Time { get; set; }
    public string Label { get; set; } = "";

    public float PosX { get; set; }
    public float PosY { get; set; }
    public float VelX { get; set; }
    public float VelY { get; set; }
    public float AccX { get; set; }
    public float AccY { get; set; }
    public float HedX { get; set; }
    public float HedY { get; set; }

    public string AttackBinary { get; set; } = "";
}


