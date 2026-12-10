using System;
using System.Collections.Generic;
using System.Linq;
using CoreMatrix = KalmanFilter.Core.Matrix;

namespace StringViewerWpf
{
    public enum InitialShape
    {
        FirstMode,      // sin(πx/L)
        Modes1Plus3,    // sin(πx/L) + sin(3πx/L)
        TrianglePluck   // треугольная форма (щипок за середину)
    }

    public class StringSimConfig
    {
        public int N = 10;              // число внутренних узлов
        public double L = 1.0;          // длина струны
        public double dt = 0.01;        // шаг по времени
        public double Rho = 1.0;        // плотность
        public double S = 1.0;          // площадь сечения
        public double T0 = 10.0;        // натяжение
        public double EI = 0.1;         // изгибная жёсткость
        public double Sigma = 0.1;      // σ шума измерения (R = σ²·I)
        public double Qdiag = 1e-6;     // ковариация шума процесса (Q·I)
        public double P0 = 10.0;        // начальная ковариация (P0·I)
        public double Damping = 0.0;    // коэффициент затухания δ, 1/с (0 — без затухания)
        public int[] SensorNodes = { 4, 1 }; // узлы датчиков (0-based)
        public InitialShape Shape = InitialShape.FirstMode;
        public int Seed = 42;
    }

    public class StringSimulator
    {
        public StringSimConfig Config { get; }
        public int StepCount { get; private set; }
        public double Time => StepCount * Config.dt;

        private readonly CoreMatrix Phi;
        private readonly CoreMatrix H, G, Q, R;
        private List<double> xTrue;
        private readonly Random rng;
        private readonly int stateSize, numSensors;
        private readonly global::KalmanFilter.KalmanFilter kf;
        private readonly global::KalmanFilter.eSRCF esrcf;

        private double sqErrKf, sqErrE, sqErrMeas, sqSignal;

        public double[] TruthNodes { get; private set; }
        public double[] EstimateKf { get; private set; }
        public double[] EstimateEsrcf { get; private set; }
        public double[] Measurements { get; private set; }

        public double RmsKf => Math.Sqrt(sqErrKf / Math.Max(StepCount, 1));
        public double RmsEsrcf => Math.Sqrt(sqErrE / Math.Max(StepCount, 1));
        public double RmsMeasurement => Math.Sqrt(sqErrMeas / Math.Max(StepCount, 1));
        public double RmsSignal => Math.Sqrt(sqSignal / Math.Max(StepCount, 1));

        public StringSimulator(StringSimConfig cfg)
        {
            Config = cfg;
            int N = cfg.N;
            stateSize = 2 * N;
            numSensors = cfg.SensorNodes.Length;
            double dx = cfg.L / (N + 1);

            double alpha = cfg.T0 / (cfg.Rho * cfg.S * dx * dx);
            double beta = cfg.EI / (cfg.Rho * cfg.S * Math.Pow(dx, 4));

            // Матрица жёсткости K (шаблон [-β, α+4β, −2α−6β, α+4β, −β])
            var K = new CoreMatrix(N, N);
            for (int i = 0; i < N; i++)
            {
                K.elem[i][i] = -2.0 * alpha - 6.0 * beta;
                if (i > 0) K.elem[i][i - 1] = alpha + 4.0 * beta;
                if (i < N - 1) K.elem[i][i + 1] = alpha + 4.0 * beta;
                if (i > 1) K.elem[i][i - 2] = -beta;
                if (i < N - 2) K.elem[i][i + 2] = -beta;
            }

            // A = [0 I; K  −2δI]
            var A = new CoreMatrix(stateSize, stateSize);
            for (int i = 0; i < N; i++)
            {
                A.elem[i][N + i] = 1.0;
                A.elem[N + i][N + i] = -2.0 * cfg.Damping;
                for (int j = 0; j < N; j++)
                    A.elem[N + i][j] = K.elem[i][j];
            }

            // Phi = exp(A·dt) через scaling-and-squaring
            int m = 0;
            double normAdt = 0.0;
            for (int i = 0; i < stateSize; i++)
            {
                double rowSum = 0.0;
                for (int j = 0; j < stateSize; j++)
                    rowSum += Math.Abs(A.elem[i][j]);
                normAdt = Math.Max(normAdt, rowSum);
            }
            normAdt *= cfg.dt;
            while (normAdt / (1 << m) > 0.5) m++;

            double dts = cfg.dt / (1 << m);
            Phi = CoreMatrix.BuildI(stateSize);
            var term = CoreMatrix.BuildI(stateSize);
            for (int k = 1; k <= 12; k++)
            {
                term = term.Multiply(A) * dts;
                term = term * (1.0 / k);
                Phi = Phi + term;
            }
            for (int sq = 0; sq < m; sq++)
                Phi = Phi.Multiply(Phi);

            // Наблюдение
            H = new CoreMatrix(numSensors, stateSize);
            for (int s = 0; s < numSensors; s++)
                H.elem[s][cfg.SensorNodes[s]] = 1.0;

            var B = new CoreMatrix(stateSize, 1);      // управления нет
            G = CoreMatrix.BuildI(stateSize);          // шум на все состояния
            Q = CoreMatrix.BuildI(stateSize) * cfg.Qdiag;
            R = CoreMatrix.BuildI(numSensors) * (cfg.Sigma * cfg.Sigma);
            var P = CoreMatrix.BuildI(stateSize) * cfg.P0;

            var x0 = new List<double>(new double[stateSize]);
            kf = new global::KalmanFilter.KalmanFilter(Phi, B, G, H, Q, R, P, new List<double>(x0));
            esrcf = new global::KalmanFilter.eSRCF(Phi, B, G, H, Q, R, P, new List<double>(x0));

            rng = new Random(cfg.Seed);
            xTrue = new List<double>(new double[stateSize]);

            Func<double, double> shape = GetShape(cfg.Shape);
            for (int i = 0; i < N; i++)
                xTrue[i] = shape((i + 1) * dx / cfg.L);

            TruthNodes = new double[N];
            EstimateKf = new double[N];
            EstimateEsrcf = new double[N];
            Measurements = new double[numSensors];
            StepCount = 0;
        }

        private static Func<double, double> GetShape(InitialShape shape)
        {
            switch (shape)
            {
                case InitialShape.Modes1Plus3:
                    return x => Math.Sin(Math.PI * x) + Math.Sin(3.0 * Math.PI * x);
                case InitialShape.TrianglePluck:
                    return x => 1.0 - Math.Abs(2.0 * x - 1.0);
                default:
                    return x => Math.Sin(Math.PI * x);
            }
        }

        public void Step()
        {
            int N = Config.N;
            StepCount++;

            // эволюция истины
            xTrue = Phi.Multiply(xTrue);

            // измерения с шумом
            var z = new List<double>();
            for (int s = 0; s < numSensors; s++)
                z.Add(xTrue[Config.SensorNodes[s]] + NextGaussian() * Config.Sigma);

            // шаг фильтров (Correction + Predict == Update у eSRCF)
            kf.Correction(z);
            kf.Predict();
            esrcf.Update(z);

            // срез на текущий шаг (истина), оценки — прогноз на следующий
            var xKf = kf.StateEstimate;
            var xE = esrcf.StateEstimate;
            var xTrueNext = Phi.Multiply(xTrue);

            double truth = xTrueNext[Config.SensorNodes[0]];
            sqErrKf += Math.Pow(xKf[Config.SensorNodes[0]] - truth, 2);
            sqErrE += Math.Pow(xE[Config.SensorNodes[0]] - truth, 2);
            sqErrMeas += Math.Pow(z[0] - xTrue[Config.SensorNodes[0]], 2);
            sqSignal += truth * truth;

            for (int i = 0; i < N; i++)
            {
                TruthNodes[i] = xTrueNext[i];
                EstimateKf[i] = xKf[i];
                EstimateEsrcf[i] = xE[i];
            }
            for (int s = 0; s < numSensors; s++)
                Measurements[s] = z[s];
        }

        private double NextGaussian()
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }
    }
}
