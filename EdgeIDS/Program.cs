using System.Diagnostics;
using System.Globalization;
using System.Text;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace EdgeIdsDotNet
{
    internal static partial class Program
    {
        private const int Seed = 42;

        // Use the noisy signals (more realistic). Set false to use clean columns.
        private const bool UseNoisySignals = true;

        // Normal label mapping: if your dataset uses something else for normal, add it here.
        private static readonly HashSet<string> NormalAliases = new(StringComparer.OrdinalIgnoreCase)
        {
            "normal", "benign", "none", "no_attack", "0"
        };

        // Simple plausibility thresholds (tune after inspecting distributions)
        private const float MaxSpeed = 120f;       // dataset units; set generous initially
        private const float MaxAccel = 40f;
        private const float MaxPosJump = 500f;
        private const float MinInterval = 1e-6f;   // detect near-zero dt

        public static void Main()
        {
            Console.WriteLine("Paste FULL path to the VeReMi CSV/TSV file and press Enter:");
            string path = (Console.ReadLine() ?? "").Trim().Trim('"');

            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            {
                Console.WriteLine("ERROR: Invalid file path.");
                Console.WriteLine(@"Example: C:\Users\You\Downloads\veremi.csv");
                return;
            }

            var ml = new MLContext(seed: Seed);

            Console.WriteLine("\nLoading + feature engineering (this may take a bit)...");
            var rows = LoadVeremiKaggleOnly(path, UseNoisySignals);

            Console.WriteLine($"Loaded rows: {rows.Count:n0}");
            if (rows.Count == 0)
            {
                Console.WriteLine("ERROR: No rows loaded. Check delimiter (CSV vs TSV) and file content.");
                return;
            }

            var data = ml.Data.LoadFromEnumerable(rows);

            // ~70/15/15 split
            var split1 = ml.Data.TrainTestSplit(data, testFraction: 0.15, seed: Seed);
            var split2 = ml.Data.TrainTestSplit(split1.TrainSet, testFraction: 0.1765, seed: Seed);

            var train = split2.TrainSet;
            var valid = split2.TestSet;
            var test = split1.TestSet;

            // Stage 2 model: multiclass classifier for attack_type
            var pipeline =
                // keep a readable copy for confusion matrices
                ml.Transforms.CopyColumns(outputColumnName: "LabelText", inputColumnName: nameof(FeatureRow.Label))

                // IMPORTANT: overwrite the actual Label column with a Key label
                .Append(ml.Transforms.Conversion.MapValueToKey(
                    outputColumnName: nameof(FeatureRow.Label),
                    inputColumnName: nameof(FeatureRow.Label)))

                // Features
                .Append(ml.Transforms.Concatenate(
                    "Features",
                    nameof(FeatureRow.PosDelta),
                    nameof(FeatureRow.MsgInterval),
                    nameof(FeatureRow.SpeedMag),
                    nameof(FeatureRow.AccelMag),
                    nameof(FeatureRow.SpeedPosConsistency),
                    nameof(FeatureRow.HeadingAlignment)
                ))

                .Append(ml.MulticlassClassification.Trainers.LightGbm(
                    labelColumnName: nameof(FeatureRow.Label),
                    featureColumnName: "Features"))

                // Convert predicted label back to string
                .Append(ml.Transforms.Conversion.MapKeyToValue(
                    outputColumnName: "PredictedLabel",
                    inputColumnName: "PredictedLabel"));

            Console.WriteLine("\nTraining Stage 2 model...");
            var model = pipeline.Fit(train);

            Console.WriteLine("\nValidation metrics (Stage 2 only):");
            EvaluateMulticlass(ml, model, valid);

            Console.WriteLine("\nTest metrics (Stage 2 only):");
            var testPred = model.Transform(test);
            var metrics = ml.MulticlassClassification.Evaluate(
                testPred,
                labelColumnName: nameof(FeatureRow.Label),
                scoreColumnName: "Score");
            PrintMetrics(metrics);

            Console.WriteLine("\nEnd-to-end evaluation (Stage 1 rules + Stage 2 ML) on TEST:");
            EvaluateEndToEndWithRules(ml, model, test);

            Console.WriteLine("\nConfusion matrices per attack type (one-vs-rest) on TEST:");
            PrintPerLabelConfusion(ml, testPred);

            Console.WriteLine("\nRobustness: small perturbations on TEST:");
            RobustnessPerturbationTest(ml, model, test, noiseStd: 0.02, seed: Seed);

            Console.WriteLine("\nRobustness: evasion drift on TEST:");
            RobustnessEvasionDriftTest(ml, model, test, driftPerStep: 0.01, steps: 10);

            Console.WriteLine("\nInference latency percentiles (Stage 2 only) on TEST:");
            MeasureLatency(ml, model, test, sampleCount: 5000);

            Console.WriteLine("\nDone.");
        }

        //data loading
        private static List<FeatureRow> LoadVeremiKaggleOnly(string path, bool noisy)
        {
            using var reader = new StreamReader(path);

            string? headerLine = reader.ReadLine();
            if (string.IsNullOrWhiteSpace(headerLine)) return new List<FeatureRow>();

            // Detect delimiter (your screenshot looks TSV-like; Kaggle sometimes provides CSV)
            char delim = headerLine.Contains('\t') ? '\t' : ',';

            string[] headers = SplitLine(headerLine, delim).Select(h => h.Trim()).ToArray();

            int Idx(string name)
            {
                int idx = Array.FindIndex(headers, h => string.Equals(h, name, StringComparison.OrdinalIgnoreCase));
                if (idx < 0) throw new InvalidOperationException($"Missing required column: {name}");
                return idx;
            }

            // Required columns
            int iType = Idx("type");
            int iTime = Idx("rcvTime");
            int iAttackType = Idx("attack_type");

            // Optional
            int iAttack = Array.FindIndex(headers, h => string.Equals(h, "attack", StringComparison.OrdinalIgnoreCase));

            // Choose noisy vs clean channels
            int iPos0 = Idx(noisy ? "pos_noise_0" : "pos_0");
            int iPos1 = Idx(noisy ? "pos_noise_1" : "pos_1");
            int iSpd0 = Idx(noisy ? "spd_noise_0" : "spd_0");
            int iSpd1 = Idx(noisy ? "spd_noise_1" : "spd_1");
            int iAcl0 = Idx(noisy ? "acl_noise_0" : "acl_0");
            int iAcl1 = Idx(noisy ? "acl_noise_1" : "acl_1");
            int iHed0 = Idx(noisy ? "hed_noise_0" : "hed_0");
            int iHed1 = Idx(noisy ? "hed_noise_1" : "hed_1");

            var raw = new List<RawRow>(capacity: 250_000);

            string? line;
            while ((line = reader.ReadLine()) != null)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;

                var parts = SplitLine(line, delim);
                if (parts.Length < headers.Length) continue; // skip malformed

                string veh = parts[iType].Trim();
                float t = ParseFloat(parts[iTime]);

                string label = NormalizeLabel(parts[iAttackType].Trim());
                if (string.IsNullOrWhiteSpace(label)) continue;

                raw.Add(new RawRow
                {
                    VehicleId = veh,
                    Time = t,
                    Label = label,
                    PosX = ParseFloat(parts[iPos0]),
                    PosY = ParseFloat(parts[iPos1]),
                    VelX = ParseFloat(parts[iSpd0]),
                    VelY = ParseFloat(parts[iSpd1]),
                    AccX = ParseFloat(parts[iAcl0]),
                    AccY = ParseFloat(parts[iAcl1]),
                    HedX = ParseFloat(parts[iHed0]),
                    HedY = ParseFloat(parts[iHed1]),
                    AttackBinary = iAttack >= 0 ? parts[iAttack].Trim() : ""
                });
            }

            // Feature engineering: deltas per "type" group, ordered by rcvTime
            var feat = new List<FeatureRow>(raw.Count);

            foreach (var g in raw.GroupBy(r => r.VehicleId))
            {
                var ordered = g.OrderBy(r => r.Time).ToList();
                RawRow? prev = null;

                foreach (var r in ordered)
                {
                    float dx = 0f, dy = 0f, dt = 0f;
                    if (prev != null)
                    {
                        dx = r.PosX - prev.PosX;
                        dy = r.PosY - prev.PosY;
                        dt = Math.Max(0f, r.Time - prev.Time);
                    }

                    float posDelta = (float)Math.Sqrt(dx * dx + dy * dy);
                    float speedMag = (float)Math.Sqrt(r.VelX * r.VelX + r.VelY * r.VelY);
                    float accelMag = (float)Math.Sqrt(r.AccX * r.AccX + r.AccY * r.AccY);

                    // Consistency: reported speed vs computed from position delta / dt
                    float computedSpeed = (dt > 1e-9f) ? (posDelta / dt) : 0f;
                    float speedPosConsistency = (computedSpeed > 1e-6f) ? (speedMag / computedSpeed) : 1f;

                    // Heading alignment: treat hed_0/hed_1 as a direction vector and compare to movement vector
                    float headingAlignment = 0f; // radians, 0..pi
                    if (posDelta > 1e-6f)
                    {
                        double moveAngle = Math.Atan2(dy, dx);
                        double headAngle = Math.Atan2(r.HedY, r.HedX);
                        headingAlignment = (float)AngleDiff(moveAngle, headAngle);
                    }

                    feat.Add(new FeatureRow
                    {
                        Label = r.Label,
                        VehicleId = r.VehicleId,
                        Time = r.Time,
                        PosDelta = posDelta,
                        MsgInterval = dt,
                        SpeedMag = speedMag,
                        AccelMag = accelMag,
                        SpeedPosConsistency = speedPosConsistency,
                        HeadingAlignment = headingAlignment
                    });

                    prev = r;
                }
            }

            return feat;
        }

        private static string NormalizeLabel(string label)
        {
            if (NormalAliases.Contains(label)) return "Normal";
            return label;
        }


        private static bool RuleFilter(FeatureRow r)
        {
            if (r.SpeedMag > MaxSpeed) return true;
            if (r.AccelMag > MaxAccel) return true;
            if (r.PosDelta > MaxPosJump) return true;

            if (r.MsgInterval > 0 && r.MsgInterval < MinInterval) return true;

            if (r.PosDelta > 1e-3f && r.HeadingAlignment > (float)(Math.PI * 0.75))
                return true;

            return false;
        }

        private static void EvaluateMulticlass(MLContext ml, ITransformer model, IDataView data)
        {
            var pred = model.Transform(data);
            var metrics = ml.MulticlassClassification.Evaluate(
                pred,
                labelColumnName: nameof(FeatureRow.Label),
                scoreColumnName: "Score");

            PrintMetrics(metrics);
        }


        private static void PrintMetrics(MulticlassClassificationMetrics m)
        {
            Console.WriteLine($"MicroAccuracy: {m.MicroAccuracy:F4}");
            Console.WriteLine($"MacroAccuracy: {m.MacroAccuracy:F4}");
            Console.WriteLine($"LogLoss:       {m.LogLoss:F4}");
            Console.WriteLine($"LogLossRed.:   {m.LogLossReduction:F4}");
        }

        private static void EvaluateEndToEndWithRules(MLContext ml, ITransformer model, IDataView test)
        {
            var rows = ml.Data.CreateEnumerable<FeatureRow>(test, reuseRowObject: false).ToList();
            var predEngine = ml.Model.CreatePredictionEngine<FeatureRow, PredOut>(model);

            int tp = 0, fp = 0, tn = 0, fn = 0;

            foreach (var r in rows)
            {
                bool actualAttack = !string.Equals(r.Label, "Normal", StringComparison.OrdinalIgnoreCase);

                bool predictedAttack;
                if (RuleFilter(r))
                {
                    predictedAttack = true;
                }
                else
                {
                    var p = predEngine.Predict(r);
                    predictedAttack = !string.Equals(p.PredictedLabel, "Normal", StringComparison.OrdinalIgnoreCase);
                }

                if (actualAttack && predictedAttack) tp++;
                else if (!actualAttack && predictedAttack) fp++;
                else if (!actualAttack && !predictedAttack) tn++;
                else fn++;
            }

            double precision = tp + fp == 0 ? 0 : (double)tp / (tp + fp);
            double recall = tp + fn == 0 ? 0 : (double)tp / (tp + fn);
            double f1 = (precision + recall) == 0 ? 0 : 2 * precision * recall / (precision + recall);
            double acc = (double)(tp + tn) / Math.Max(1, tp + tn + fp + fn);

            Console.WriteLine($"Accuracy:  {acc:F4}");
            Console.WriteLine($"Precision: {precision:F4}");
            Console.WriteLine($"Recall:    {recall:F4}");
            Console.WriteLine($"F1:        {f1:F4}");
            Console.WriteLine($"TP={tp}, FP={fp}, TN={tn}, FN={fn}");
        }

        // “Confusion matrices per attack type” = one-vs-rest counts per label
        private static void PrintPerLabelConfusion(MLContext ml, IDataView predictions)
        {
            var preds = ml.Data.CreateEnumerable<PredRow>(predictions, reuseRowObject: false).ToList();
            var labels = preds.Select(p => p.Label)
                              .Concat(preds.Select(p => p.PredictedLabel))
                              .Where(s => !string.IsNullOrWhiteSpace(s))
                              .Distinct(StringComparer.OrdinalIgnoreCase)
                              .OrderBy(x => x);

            foreach (var lbl in labels)
            {
                int tp = 0, fp = 0, tn = 0, fn = 0;

                foreach (var r in preds)
                {
                    bool actual = string.Equals(r.Label, lbl, StringComparison.OrdinalIgnoreCase);
                    bool pred = string.Equals(r.PredictedLabel, lbl, StringComparison.OrdinalIgnoreCase);

                    if (actual && pred) tp++;
                    else if (!actual && pred) fp++;
                    else if (!actual && !pred) tn++;
                    else fn++;
                }

                double precision = tp + fp == 0 ? 0 : (double)tp / (tp + fp);
                double recall = tp + fn == 0 ? 0 : (double)tp / (tp + fn);
                double f1 = (precision + recall) == 0 ? 0 : 2 * precision * recall / (precision + recall);

                Console.WriteLine($"\nLabel: {lbl}");
                Console.WriteLine($"TP={tp}, FP={fp}, TN={tn}, FN={fn}");
                Console.WriteLine($"Precision={precision:F4}, Recall={recall:F4}, F1={f1:F4}");
            }
        }

        private static void RobustnessPerturbationTest(MLContext ml, ITransformer model, IDataView test, double noiseStd, int seed)
        {
            var rng = new Random(seed);
            var rows = ml.Data.CreateEnumerable<FeatureRow>(test, reuseRowObject: false).ToList();
            var predEngine = ml.Model.CreatePredictionEngine<FeatureRow, PredOut>(model);

            int correctBase = 0, correctNoisy = 0;

            foreach (var r in rows)
            {
                var basePred = predEngine.Predict(r).PredictedLabel;
                if (string.Equals(basePred, r.Label, StringComparison.OrdinalIgnoreCase)) correctBase++;

                var noisy = r.Clone();
                noisy.PosDelta = Math.Max(0f, noisy.PosDelta + (float)(noiseStd * BoxMuller(rng)));
                noisy.MsgInterval = Math.Max(0f, noisy.MsgInterval + (float)(noiseStd * BoxMuller(rng)));
                noisy.SpeedMag = Math.Max(0f, noisy.SpeedMag + (float)(noiseStd * BoxMuller(rng)));
                noisy.AccelMag = Math.Max(0f, noisy.AccelMag + (float)(noiseStd * BoxMuller(rng)));
                noisy.SpeedPosConsistency = Math.Max(0f, noisy.SpeedPosConsistency + (float)(noiseStd * BoxMuller(rng)));
                noisy.HeadingAlignment = Math.Max(0f, noisy.HeadingAlignment + (float)(noiseStd * BoxMuller(rng)));

                var noisyPred = predEngine.Predict(noisy).PredictedLabel;
                if (string.Equals(noisyPred, r.Label, StringComparison.OrdinalIgnoreCase)) correctNoisy++;
            }

            Console.WriteLine($"Baseline accuracy: {(double)correctBase / rows.Count:F4}");
            Console.WriteLine($"Noisy accuracy:    {(double)correctNoisy / rows.Count:F4}  (noiseStd={noiseStd})");
        }

        private static void RobustnessEvasionDriftTest(MLContext ml, ITransformer model, IDataView test, double driftPerStep, int steps)
        {
            var rows = ml.Data.CreateEnumerable<FeatureRow>(test, reuseRowObject: false)
                              .Where(r => !string.Equals(r.Label, "Normal", StringComparison.OrdinalIgnoreCase))
                              .Take(3000)
                              .ToList();

            var predEngine = ml.Model.CreatePredictionEngine<FeatureRow, PredOut>(model);

            int evaded = 0;
            foreach (var r in rows)
            {
                var cur = r.Clone();

                for (int i = 0; i < steps; i++)
                {
                    var pred = predEngine.Predict(cur).PredictedLabel;

                    // Evasion success = classifier says "Normal"
                    if (string.Equals(pred, "Normal", StringComparison.OrdinalIgnoreCase))
                    {
                        evaded++;
                        break;
                    }

                    // Drift suspicious magnitudes down (simple evasion simulation)
                    cur.PosDelta = (float)(cur.PosDelta * (1.0 - driftPerStep));
                    cur.SpeedMag = (float)(cur.SpeedMag * (1.0 - driftPerStep));
                    cur.AccelMag = (float)(cur.AccelMag * (1.0 - driftPerStep));
                    cur.HeadingAlignment = (float)(cur.HeadingAlignment * (1.0 - driftPerStep));
                }
            }

            Console.WriteLine($"Evasion success rate: {(double)evaded / Math.Max(1, rows.Count):F4}  (steps={steps}, driftPerStep={driftPerStep})");
        }

        private static void MeasureLatency(MLContext ml, ITransformer model, IDataView test, int sampleCount)
        {
            var rows = ml.Data.CreateEnumerable<FeatureRow>(test, reuseRowObject: false).Take(sampleCount).ToList();
            var predEngine = ml.Model.CreatePredictionEngine<FeatureRow, PredOut>(model);

            // Warm-up
            for (int i = 0; i < Math.Min(200, rows.Count); i++) predEngine.Predict(rows[i]);

            var times = new List<double>(rows.Count);
            var sw = new Stopwatch();

            foreach (var r in rows)
            {
                sw.Restart();
                predEngine.Predict(r);
                sw.Stop();
                times.Add(sw.Elapsed.TotalMilliseconds);
            }

            times.Sort();
            Console.WriteLine($"Samples: {times.Count}");
            Console.WriteLine($"P50: {Percentile(times, 0.50):F4} ms");
            Console.WriteLine($"P95: {Percentile(times, 0.95):F4} ms");
            Console.WriteLine($"P99: {Percentile(times, 0.99):F4} ms");
            Console.WriteLine($"Max: {times[^1]:F4} ms");
        }

        private static double Percentile(List<double> sorted, double p)
        {
            if (sorted.Count == 0) return 0;
            double idx = (sorted.Count - 1) * p;
            int lo = (int)Math.Floor(idx);
            int hi = (int)Math.Ceiling(idx);
            if (lo == hi) return sorted[lo];
            double w = idx - lo;
            return sorted[lo] * (1 - w) + sorted[hi] * w;
        }

        private static string[] SplitLine(string line, char delimiter)
        {
            // TSV: simple split
            if (delimiter == '\t') return line.Split('\t');

            // CSV: minimal quote-aware split
            var result = new List<string>();
            var cur = new StringBuilder();
            bool inQuotes = false;

            for (int i = 0; i < line.Length; i++)
            {
                char ch = line[i];
                if (ch == '"')
                {
                    if (inQuotes && i + 1 < line.Length && line[i + 1] == '"')
                    {
                        cur.Append('"');
                        i++;
                    }
                    else
                    {
                        inQuotes = !inQuotes;
                    }
                }
                else if (ch == ',' && !inQuotes)
                {
                    result.Add(cur.ToString());
                    cur.Clear();
                }
                else
                {
                    cur.Append(ch);
                }
            }
            result.Add(cur.ToString());
            return result.ToArray();
        }

        private static float ParseFloat(string s)
        {
            if (string.IsNullOrWhiteSpace(s)) return 0f;
            if (float.TryParse(s.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var v)) return v;
            if (float.TryParse(s.Trim(), NumberStyles.Float, CultureInfo.CurrentCulture, out v)) return v;
            return 0f;
        }

        private static double BoxMuller(Random rng)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
        }

        private static double AngleDiff(double a, double b)
        {
            double diff = Math.Abs(a - b) % (2 * Math.PI);
            return diff > Math.PI ? (2 * Math.PI - diff) : diff; // 0..pi
        }
    }
}
