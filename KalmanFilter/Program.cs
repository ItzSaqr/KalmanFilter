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
            // модель: состояние = [позиция; скорость], шаг dt = 1
            double dt = 1.0;

            var F = new Matrix(new List<List<double>>
            {
                new List<double> { 1, dt },
                new List<double> { 0, 1 },
            });
            var H = new Matrix(new List<List<double>> { new List<double> { 1, 0 } }); // видим только позицию
            var G = Matrix.BuildIdentity(2);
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

            Matrix I = Matrix.BuildIdentity(P.rows);
            P = (I - K.Multiply(H)).Multiply(P);
        }

    }
}
