using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using KalmanFilter.Core;

namespace KalmanFilter
{
    internal class Program
    {
        static void Main(string[] args)
        {
            // проверка диагноза: при уменьшении разброса масштабов (меньше n)
            // eSRCF должен сойтись с KF
            //for (int n = 3; n <= 8; n += 2)
            //{
            //    Console.WriteLine($"--- IllConditioned, n = {n} (разброс 1e{n - 1}) ---");
            //    FilterTests.IllConditioned(n, 200, 3);
            //}
            //Console.WriteLine("--- PreciseMeasurement ---");
            //FilterTests.PreciseMeasurement();
            //Console.WriteLine("--- CorrelatedPrior ---");
            //FilterTests.CorrelatedPrior();
            //Console.WriteLine("--- TwoSensors ---");
            //FilterTests.TwoSensors();

            //Console.WriteLine("--- ARMSE ---");
            //FilterTests.Armse(200, 400);

            FilterTests.StringTest();
        }

        static void Test1()
        {
            // модель: состояние = [позиция; скорость], шаг dt = 1
            double dt = 1.0;

            var F = new Matrix(new List<List<double>>
            {
                new List<double> { 1, dt },
                new List<double> { 0, 1 },
            });
            var H = new Matrix(new List<List<double>> { new List<double> { 1, 0 } }); // видим только позицию
            var G = Matrix.BuildI(2);
            var B = new Matrix(2, 1); // управления нет, но матрица нужна конструктору
            var Q = new Matrix(new List<List<double>>
            {
                new List<double> { 0.01, 0 },
                new List<double> { 0, 0.01 },
            });
            double r = 4.0; // дисперсия шума измерения (сигма = 2)
            var R = new Matrix(new List<List<double>> { new List<double> { r } });
            var P = new Matrix(new List<List<double>>
            {
                new List<double> { 100, 0 },
                new List<double> { 0, 100 },
            });

            var filter = new KalmanFilter(F, B, G, H, Q, R, P, new List<double> { 0, 0.5 });

            // истина: старт с позиции 0, скорость 0.5
            var rng = new Random(42);
            double trueSpeed = 0.5;

            using (var writer = new StreamWriter("kalman_test.csv"))
            {
                writer.WriteLine("t;true;measurement;filtered");

                for (int t = 0; t < 100; t++)
                {
                    double truePos = trueSpeed * t;
                    // измерение = истина + гауссов шум с сигмой 2
                    double z = truePos + 2.0 * NextGaussian(rng);

                    filter.Predict();
                    filter.Correction(new List<double> { z });

                    writer.WriteLine($"{t};{truePos:F3};{z:F3};{filter.Position:F3}");
                }
            }

            Console.WriteLine("Готово: kalman_test.csv (колонки: t; true; measurement; filtered)");
        }

        static void Test2()
        {
            double dt = 1.0;
            var F = new Matrix(new List<List<double>> { new List<double> { 1, dt }, new List<double> { 0, 1 } });
            var H = new Matrix(new List<List<double>> { new List<double> { 1, 0 } });
            var G = Matrix.BuildI(2);
            var B = new Matrix(2, 1);
            var Q = new Matrix(new List<List<double>> { new List<double> { 0.01, 0 }, new List<double> { 0, 0.01 } });
            var R = new Matrix(new List<List<double>> { new List<double> { 4.0 } });
            var P = new Matrix(new List<List<double>> { new List<double> { 100, 0 }, new List<double> { 0, 100 } });

            var kf = new KalmanFilter(F, B, G, H, Q, R, P, new List<double> { 0, 0.5 });
            var esrcf = new eSRCF(F, B, G, H, Q, R, P, new List<double> { 0, 0.5 });

            var rng = new Random(42);
            double maxDiff = 0;
            for (int t = 0; t < 100; t++)
            {
                double z = 0.5 * t + 2.0 * NextGaussian(rng);
                kf.Correction(new List<double> { z });
                kf.Predict();
                esrcf.Update(new List<double> { z });
                {
                    var xKf = kf.StateEstimate;
                    var xE = esrcf.StateEstimate;
                    for (int i = 0; i < xKf.Count; i++)
                        maxDiff = Math.Max(maxDiff, Math.Abs(xKf[i] - xE[i]));
                }
            }
            Console.WriteLine($"max |x_kf - x_esrcf| = {maxDiff:E2}");
        }

        // Бокс-Мюллер: стандартное гауссово число
        static double NextGaussian(Random rng)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }
    }

    public class KalmanFilter
    {
        private Matrix F; // матрица перехода состояния
        private Matrix B; // матрица управления
        private Matrix G; // матрица шума процесса
        private Matrix H; // матрица наблюдения
        private Matrix Q; // ковариация процесса
        private Matrix R; // ковариация измерения
        private Matrix P; // ковариация ошибки
        private Matrix x; // вектор состояния

        public double Position => x.elem[0][0];
        public List<double> StateEstimate => x.elem.Select(r => r[0]).ToList();
        public Matrix Covariance => P;

        public KalmanFilter(Matrix F, Matrix B, Matrix G, Matrix H, Matrix Q, Matrix R, Matrix P, List<double> x)
        {
            this.F = F;
            this.B = B;
            this.G = G;
            this.H = H;
            this.Q = Q;
            this.R = R;
            this.P = P;
            this.x = new Matrix(x);
        }

        public void Predict()
        {
            x = F.Multiply(x);
            P = F.Multiply(P).Multiply(F.Transpose()) + G.Multiply(Q).Multiply(G.Transpose());
        }

        public void Predict(List<double> _u)
        {
            var u = new Matrix(_u);
            x = F.Multiply(x) + B.Multiply(u);
            P = F.Multiply(P).Multiply(F.Transpose()) + G.Multiply(Q).Multiply(G.Transpose());
        }

        public void Correction(List<double> _z)
        {
            Matrix z = new Matrix(_z);
            Matrix y = z - H.Multiply(x);

            Matrix S = H.Multiply(P).Multiply(H.Transpose()) + R;

            Matrix K = P.Multiply(H.Transpose()).Multiply(S.Inverse());

            x = x + K.Multiply(y);

            Matrix I = Matrix.BuildI(P.rows);
            P = (I - K.Multiply(H)).Multiply(P);
        }

    }

    public class eSRCF
    {
        private Matrix F; // матрица перехода состояния
        private Matrix B; // матрица управления
        private Matrix G; // матрица шума процесса
        private Matrix H; // матрица наблюдения
        private Matrix Q; // ковариация процесса
        private Matrix R; // ковариация измерения
        private Matrix P; // ковариация ошибки
        private Matrix x; // вектор состояния

        // нижние треугольные факторы Холецкого
        private Matrix SP; // нач ковариация ошибки
        private Matrix SR; // ковариация шума измерений
        private Matrix SQ; // ковариация шума процесса

        private Matrix z; // начальная оценка состояния -> текущее состояние
        public List<double> StateEstimate => SP.Multiply(z.elem.Select(r => r[0]).ToList());
        public Matrix CovarianceFactor => SP;

        public eSRCF(Matrix F, Matrix B, Matrix G, Matrix H, Matrix Q, Matrix R, Matrix P, List<double> x)
        {
            this.F = F;
            this.B = B;
            this.G = G;
            this.H = H;
            this.Q = Q;
            this.R = R;
            this.P = P;
            this.x = new Matrix(x);

            SP = P.LLtDecomposition();
            SR = R.LLtDecomposition();
            SQ = Q.LLtDecomposition();

            z = new Matrix(SP.SolveLowerTriangular(x));
        }

        public void Update(List<double> y, List<double> u = null)
        {
            Matrix SRt = SR.Transpose();
            Matrix SPtHt = SP.Transpose().Multiply(H.Transpose());
            Matrix SPtFt = SP.Transpose().Multiply(F.Transpose());
            Matrix SQtGt = SQ.Transpose().Multiply(G.Transpose());
            Matrix SRy = -1 * new Matrix(SR.SolveLowerTriangular(y));
            Matrix Vertical1 = Matrix.VerticalConcatenation(SRt, SPtHt);
            Matrix Vertical2 = Matrix.VerticalConcatenation(SPtFt, SQtGt);
            Matrix Vertical3 = Matrix.VerticalConcatenation(SRy, z);
            
            Matrix Zero1 = new Matrix(SQtGt.rows, SPtHt.cols);
            Matrix Zero2 = new Matrix(SRt.rows, SPtFt.cols);
            Matrix Zero3 = new Matrix(SQtGt.rows, SRy.cols);

            Vertical1 = Matrix.VerticalConcatenation(Vertical1, Zero1);
            Vertical2 = Matrix.VerticalConcatenation(Zero2, Vertical2);
            Vertical3 = Matrix.VerticalConcatenation(Vertical3, Zero3);

            Matrix A = Matrix.HorizontalConcatenation(Matrix.HorizontalConcatenation(Vertical1, Vertical2), Vertical3);

            A = A.QrDecomposition();

            int m = SR.rows;
            int n = SP.rows;

            Matrix SRt_e = Matrix.GetSubMatrix(A, 0, m, 0, m);
            Matrix Kt =    Matrix.GetSubMatrix(A, 0, m, m, m + n);
            Matrix e =     Matrix.GetSubMatrix(A, 0, m, m + n, A.cols);

            Matrix St =    Matrix.GetSubMatrix(A, m, m + n, m, m + n);
            Matrix zNew =  Matrix.GetSubMatrix(A, m, m + n, m + n, A.cols);
            Matrix gamma = Matrix.GetSubMatrix(A, m + n, A.rows, m + n, A.cols);

            SP = St.Transpose();
            z = zNew;
        }
    }
}
