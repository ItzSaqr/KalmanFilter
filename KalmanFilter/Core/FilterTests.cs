using System;
using System.Collections.Generic;
using System.Linq;
using KalmanFilter;

namespace KalmanFilter.Core
{
    public class FilterTests
    {
        // ARMSE-тест: модель точно соответствует фильтру (постоянная скорость),
        // одинаковые зашумлённые измерения подаются в KF и eSRCF.
        public static void Armse(int realizations = 50, int steps = 100)
        {
            double dt = 1.0;
            var F = new Matrix(new List<List<double>>
            {
                new List<double> { 1, dt },
                new List<double> { 0, 1 },
            });
            var H = new Matrix(new List<List<double>> { new List<double> { 1, 0 } });
            var G = Matrix.BuildI(2);
            var B = new Matrix(2, 1);
            var Q = new Matrix(new List<List<double>>
            {
                new List<double> { 0.01, 0 },
                new List<double> { 0, 0.01 },
            });
            var R = new Matrix(new List<List<double>> { new List<double> { 4.0 } });
            var P0 = new Matrix(new List<List<double>>
            {
                new List<double> { 100, 0 },
                new List<double> { 0, 100 },
            });
            double x0 = 0, v0 = 0.5, sigma = 2.0;

            double armseKf = 0, armseE = 0, maxDiff = 0;

            for (int r = 0; r < realizations; r++)
            {
                var rng = new Random(42 + r);

                // одна и та же последовательность измерений для обоих фильтров
                var z = new double[steps];
                for (int t = 0; t < steps; t++)
                    z[t] = x0 + v0 * t + sigma * NextGaussian(rng);

                var kf = new global::KalmanFilter.KalmanFilter(F, B, G, H, Q, R, P0, new List<double> { x0, v0 });
                var esrcf = new eSRCF(F, B, G, H, Q, R, P0, new List<double> { x0, v0 });

                double sqKf = 0, sqE = 0;
                for (int t = 0; t < steps; t++)
                {
                    var meas = new List<double> { z[t] };

                    // eSRCF.Update делает коррекцию и предсказание за один вызов,
                    // поэтому KF повторяет тот же порядок (как в Test2)
                    kf.Correction(meas);
                    kf.Predict();
                    esrcf.Update(meas);

                    double truth = x0 + v0 * (t + 1);

                    double errKf = kf.Position - truth;
                    double errE = esrcf.StateEstimate[0] - truth;
                    sqKf += errKf * errKf;
                    sqE += errE * errE;

                    var xKf = kf.StateEstimate;
                    var xE = esrcf.StateEstimate;
                    for (int i = 0; i < xKf.Count; i++)
                        maxDiff = Math.Max(maxDiff, Math.Abs(xKf[i] - xE[i]));
                }
                armseKf += Math.Sqrt(sqKf / steps);
                armseE += Math.Sqrt(sqE / steps);
            }

            armseKf /= realizations;
            armseE /= realizations;

            Console.WriteLine($"реализаций: {realizations}, шагов: {steps}, сигма шума: {sigma}");
            Console.WriteLine($"ARMSE KF    = {armseKf:F4}");
            Console.WriteLine($"ARMSE eSRCF = {armseE:F4}");
            Console.WriteLine($"max |x_kf - x_esrcf| = {maxDiff:E2}");
        }

        // Плохо обусловленная система: цепочка интеграторов размерности n
        // с масштабами компонент от 10^topExp до 10^(topExp-n+1).
        public static void IllConditioned(int n = 8, int steps = 200, int topExp = 3, bool verbose = false)
        {
            var scales = new double[n];
            for (int i = 0; i < n; i++)
                scales[i] = Math.Pow(10, topExp - i);

            // F[i][j] = 1/(j-i)! для j >= i (интеграторная цепочка, dt = 1),
            // переведённая в масштабированные координаты: F' = D F D^-1
            var F = new List<List<double>>();
            for (int i = 0; i < n; i++)
            {
                var row = new List<double>();
                for (int j = 0; j < n; j++)
                    row.Add(j >= i ? scales[i] / scales[j] / Factorial(j - i) : 0);
                F.Add(row);
            }
            var Fm = new Matrix(F);

            var H = new Matrix(new List<List<double>> { Row(0, n) });
            H.elem[0][0] = 1; // видим только первую компоненту
            var G = Matrix.BuildI(n);
            var B = new Matrix(n, 1);

            var Q = new List<List<double>>();
            var P0 = new List<List<double>>();
            for (int i = 0; i < n; i++)
            {
                var qrow = Row(0, n); qrow[i] = 1e-8;
                var prow = Row(0, n); prow[i] = 100 * scales[i] * scales[i];
                Q.Add(qrow);
                P0.Add(prow);
            }
            var Qm = new Matrix(Q);
            var P0m = new Matrix(P0);
            var R = new Matrix(new List<List<double>> { new List<double> { 1.0 } });

            // истина: старт x0 = scales, движение строго по модели (без шума процесса)
            var xTrue = new List<double>(scales);
            var x0 = new List<double>(scales.Select(s => s * 0.9)); // старт фильтров с ошибкой 10%

            var kf = new global::KalmanFilter.KalmanFilter(Fm, B, G, H, Qm, R, P0m, new List<double>(x0));
            var esrcf = new eSRCF(Fm, B, G, H, Qm, R, P0m, new List<double>(x0));

            var rng = new Random(42);
            double maxRelDiff = 0, maxAsym = 0;
            double maxRelErrKf = 0, maxRelErrE = 0;
            bool kfPd = true;
            int argmaxDiff = -1, argmaxErrE = -1;

            for (int t = 0; t < steps; t++)
            {
                xTrue = Fm.Multiply(xTrue);
                double zVal = xTrue[0] + NextGaussian(rng);
                var z = new List<double> { zVal };

                kf.Correction(z);
                kf.Predict();
                esrcf.Update(z);

                var xKf = kf.StateEstimate;
                var xE = esrcf.StateEstimate;
                for (int i = 0; i < n; i++)
                {
                    double denom = Math.Max(Math.Abs(xE[i]), 1e-300);
                    double relDiff = Math.Abs(xKf[i] - xE[i]) / denom;
                    if (relDiff > maxRelDiff) { maxRelDiff = relDiff; argmaxDiff = i; }

                    double tScale = Math.Max(Math.Abs(xTrue[i]), 1e-300);
                    maxRelErrKf = Math.Max(maxRelErrKf, Math.Abs(xKf[i] - xTrue[i]) / tScale);
                    double relErrE = Math.Abs(xE[i] - xTrue[i]) / tScale;
                    if (relErrE > maxRelErrE) { maxRelErrE = relErrE; argmaxErrE = i; }
                }

                if (verbose && (t % 20 == 19 || t < 3))
                {
                    // сравнение ковариаций: P_eSRCF = SP·SPᵀ против P из KF
                    var SPm = esrcf.CovarianceFactor;
                    var Pe = SPm.Multiply(SPm.Transpose());
                    var Pk = kf.Covariance;
                    double num = 0, den = 0;
                    for (int i = 0; i < n; i++)
                        for (int j = 0; j < n; j++)
                        {
                            num += Math.Pow(Pe.elem[i][j] - Pk.elem[i][j], 2);
                            den += Pk.elem[i][j] * Pk.elem[i][j];
                        }
                    Console.WriteLine($"t={t,3}  rel|P_e - P_kf| = {Math.Sqrt(num / den):E2}   sigma7 = {Math.Sqrt(Pk.elem[n - 1][n - 1]):E2}   kf[7]={xKf[n - 1],11:E4}  esrcf[7]={xE[n - 1],11:E4}  truth[7]={xTrue[n - 1],11:E4}");
                }

                // потеря симметричности P у обычного KF
                var P = kf.Covariance;
                double pNorm = 0, asym = 0;
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                    {
                        pNorm = Math.Max(pNorm, Math.Abs(P.elem[i][j]));
                        asym = Math.Max(asym, Math.Abs(P.elem[i][j] - P.elem[j][i]));
                    }
                maxAsym = Math.Max(maxAsym, asym / pNorm);

                try { P.LLtDecomposition(); } catch { kfPd = false; }
            }

            Console.WriteLine($"n = {n}, шагов = {steps}, масштабы: {scales[0]:E0} .. {scales[n - 1]:E0}");
            Console.WriteLine($"max относит. расхождение x_kf vs x_esrcf = {maxRelDiff:E2} (компонента {argmaxDiff})");
            Console.WriteLine($"max относит. ошибка KF vs истина         = {maxRelErrKf:E2}");
            Console.WriteLine($"max относит. ошибка eSRCF vs истина      = {maxRelErrE:E2} (компонента {argmaxErrE})");
            Console.WriteLine($"max относит. асимметрия P (KF)           = {maxAsym:E2}");
            Console.WriteLine($"P (KF) осталась положительно определённой: {kfPd}");
        }

        // Классический стресс-тест численной устойчивости: очень точное измерение
        // (R = 1e-12) при огромной априорной неопределённости (P0 = 1e8).
        // Обновление P = (I - KH)P в обычном KF — вычитание почти равных чисел:
        // K округляется к 1, и ковариация теряет точность/положительную
        // определённость. Квадратно-корневой eSRCF работает с фактором S,
        // поэтому такого сокращения у него нет.
        public static void PreciseMeasurement(int steps = 2000)
        {
            var F = new Matrix(new List<List<double>>
            {
                new List<double> { 1, 1 },
                new List<double> { 0, 1 },
            });
            var H = new Matrix(new List<List<double>> { new List<double> { 1, 0 } });
            var G = Matrix.BuildI(2);
            var B = new Matrix(2, 1);
            var Q = new Matrix(new List<List<double>>
            {
                new List<double> { 1e-10, 0 },
                new List<double> { 0, 1e-10 },
            });
            var R = new Matrix(new List<List<double>> { new List<double> { 1e-12 } });
            var P0 = new Matrix(new List<List<double>>
            {
                new List<double> { 1e8, 0 },
                new List<double> { 0, 1e8 },
            });

            double px = 1000.0, vx = 0.5, sigma = 1e-6;
            var xTrue = new List<double> { px, vx };
            var x0 = new List<double> { px + 100, vx - 1 }; // большая начальная ошибка

            var kf = new global::KalmanFilter.KalmanFilter(F, B, G, H, Q, R, P0, new List<double>(x0));
            var esrcf = new eSRCF(F, B, G, H, Q, R, P0, new List<double>(x0));

            var rng = new Random(42);
            bool kfPd = true;
            double maxErrKf = 0, maxErrE = 0;

            for (int t = 0; t < steps; t++)
            {
                xTrue = F.Multiply(xTrue);
                var z = new List<double> { xTrue[0] + sigma * NextGaussian(rng) };

                kf.Correction(z);
                kf.Predict();
                esrcf.Update(z);

                // после Correction+Predict состояние — прогноз на следующий шаг
                double truthNext = xTrue[0] + xTrue[1];
                double errKf = Math.Abs(kf.StateEstimate[0] - truthNext);
                double errE = Math.Abs(esrcf.StateEstimate[0] - truthNext);
                maxErrKf = Math.Max(maxErrKf, errKf);
                maxErrE = Math.Max(maxErrE, errE);

                var P = kf.Covariance;
                double asym = Math.Abs(P.elem[0][1] - P.elem[1][0]) /
                              Math.Max(Math.Abs(P.elem[0][0]), 1e-300);
                try { P.LLtDecomposition(); } catch { kfPd = false; }

                if (t % 400 == 399 || t < 2)
                {
                    var SPm = esrcf.CovarianceFactor;
                    double sE = SPm.elem[0][0];
                    Console.WriteLine($"t={t,4}  P00_kf={P.elem[0][0],11:E4}  P00_e={sE * sE,11:E4}  " +
                                      $"asym={asym:E1}  err_kf={errKf,9:E2}  err_e={errE,9:E2}  " +
                                      $"v_kf={kf.StateEstimate[1],9:E3}  v_e={esrcf.StateEstimate[1],9:E3}");
                }
            }

            Console.WriteLine($"шагов = {steps}, R = 1e-12, P0 = 1e8");
            Console.WriteLine($"max ошибка позиции KF    = {maxErrKf:E2}");
            Console.WriteLine($"max ошибка позиции eSRCF = {maxErrE:E2}");
            Console.WriteLine($"P (KF) осталась положительно определённой: {kfPd}");
        }

        // Тест «KF ломается, eSRCF выживает»: состояние хорошо отмасштабировано,
        // но априорная ковариация вытянута вдоль почти вырожденного направления
        // (корреляция rho ~ 1). Точное измерение позиции схлопывает эту
        // неопределённость, и апостериорная P11 в KF получается вычитанием
        // почти равных чисел ~1e8 — теряется точность и положительная
        // определённость, портится усиление, оценка расходится.
        // eSRCF работает с фактором и такого сокращения не имеет.
        public static void CorrelatedPrior(int steps = 50)
        {
            double sigma0 = 1e4;          // априорная неопределённость
            double rho = 1 - 1e-9;        // почти полная корреляция позиция-скорость
            double jitter = 2.5e-8;       // на грани численной ПО для P0 ~ 1e8

            var F = new Matrix(new List<List<double>>
            {
                new List<double> { 1, 1 },
                new List<double> { 0, 1 },
            });
            var H = new Matrix(new List<List<double>> { new List<double> { 1, 0 } });
            var G = Matrix.BuildI(2);
            var B = new Matrix(2, 1);
            var Q = new Matrix(new List<List<double>>
            {
                new List<double> { 1e-16, 0 },
                new List<double> { 0, 1e-16 },
            });
            var R = new Matrix(new List<List<double>> { new List<double> { 1e-12 } });
            var P0 = new Matrix(new List<List<double>>
            {
                new List<double> { sigma0 * sigma0, sigma0 * sigma0 * rho },
                new List<double> { sigma0 * sigma0 * rho, sigma0 * sigma0 * rho * rho + jitter },
            });

            double px = 0.0, vx = 1.0, sigma = 1e-6;
            var xTrue = new List<double> { px, vx };
            var x0 = new List<double> { px + sigma0, vx + sigma0 * rho }; // ошибка вдоль вытянутого направления

            var kf = new global::KalmanFilter.KalmanFilter(F, B, G, H, Q, R, P0, new List<double>(x0));
            var esrcf = new eSRCF(F, B, G, H, Q, R, P0, new List<double>(x0));

            var rng = new Random(42);
            bool kfPd = true;

            for (int t = 0; t < steps; t++)
            {
                xTrue = F.Multiply(xTrue);
                var z = new List<double> { xTrue[0] + sigma * NextGaussian(rng) };

                kf.Correction(z);
                kf.Predict();
                esrcf.Update(z);

                var P = kf.Covariance;
                var Pe = esrcf.CovarianceFactor;
                var PeFull = Pe.Multiply(Pe.Transpose());
                try { P.LLtDecomposition(); } catch { kfPd = false; }

                double truthNext = xTrue[0] + xTrue[1];
                double errKf = Math.Abs(kf.StateEstimate[0] - truthNext);
                double errE = Math.Abs(esrcf.StateEstimate[0] - truthNext);

                if (t < 5 || t % 10 == 9)
                    Console.WriteLine($"t={t,3}  P11_kf={P.elem[1][1],11:E4}  P11_e={PeFull.elem[1][1],11:E4}  " +
                                      $"errPos_kf={errKf,9:E2}  errPos_e={errE,9:E2}  " +
                                      $"errVel_kf={Math.Abs(kf.StateEstimate[1] - vx),9:E2}  errVel_e={Math.Abs(esrcf.StateEstimate[1] - vx),9:E2}");
            }

            Console.WriteLine($"P (KF) осталась положительно определённой: {kfPd}");
        }

        // Два датчика с почти одинаковыми измерениями: H = [1 0; 1 eps].
        // Матрица S = HPHᵀ + R почти вырождена (κ ~ 1/eps²), KF явно обращает её
        // при вычислении усиления. eSRCF S не обращает — QR обрабатывает почти
        // зависимые столбцы штатно. Sweep по eps показывает, где ломается KF.
        public static void TwoSensors(int steps = 100)
        {
            foreach (double eps in new[] { 1e-2, 1e-4, 1e-6, 1e-8, 1e-10 })
            {
                var F = new Matrix(new List<List<double>>
                {
                    new List<double> { 1, 1 },
                    new List<double> { 0, 1 },
                });
                var H = new Matrix(new List<List<double>>
                {
                    new List<double> { 1, 0 },
                    new List<double> { 1, eps },
                });
                var G = Matrix.BuildI(2);
                var B = new Matrix(2, 1);
                var Q = new Matrix(new List<List<double>>
                {
                    new List<double> { 1e-6, 0 },
                    new List<double> { 0, 1e-6 },
                });
                var R = new Matrix(new List<List<double>>
                {
                    new List<double> { 1e-12, 0 },
                    new List<double> { 0, 1e-12 },
                });
                var P0 = new Matrix(new List<List<double>>
                {
                    new List<double> { 100, 0 },
                    new List<double> { 0, 100 },
                });

                double px = 0.0, vx = 0.5, sigma = 1e-6;
                var xTrue = new List<double> { px, vx };
                var x0 = new List<double> { px + 5, vx - 0.5 };

                var kf = new global::KalmanFilter.KalmanFilter(F, B, G, H, Q, R, P0, new List<double>(x0));
                var esrcf = new eSRCF(F, B, G, H, Q, R, P0, new List<double>(x0));

                var rng = new Random(42);
                double maxErrKf = 0, maxErrE = 0, maxDiff = 0;
                bool kfPd = true;

                for (int t = 0; t < steps; t++)
                {
                    xTrue = F.Multiply(xTrue);
                    double noise = sigma * NextGaussian(rng);
                    var z = new List<double> { xTrue[0] + noise, xTrue[0] + eps * xTrue[1] + noise };

                    kf.Correction(z);
                    kf.Predict();
                    esrcf.Update(z);

                    double truthNext = xTrue[0] + xTrue[1];
                    maxErrKf = Math.Max(maxErrKf, Math.Abs(kf.StateEstimate[0] - truthNext));
                    maxErrE = Math.Max(maxErrE, Math.Abs(esrcf.StateEstimate[0] - truthNext));
                    for (int i = 0; i < 2; i++)
                        maxDiff = Math.Max(maxDiff, Math.Abs(kf.StateEstimate[i] - esrcf.StateEstimate[i]));

                    try { kf.Covariance.LLtDecomposition(); } catch { kfPd = false; }
                }

                Console.WriteLine($"eps={eps:E0}  err_kf={maxErrKf,9:E2}  err_e={maxErrE,9:E2}  " +
                                  $"|x_kf - x_e|={maxDiff,9:E2}  P_kf ПО: {kfPd}");
            }
        }

        public static void StringTest()
        {
            int N = 10; // Число внутренних узлов
            double L = 1.0; // Длина струны
            double dx = L / (N + 1); // Шаг по пространству
            double dt = 0.01; // Шаг по времени

            double rho = 1.0; // Плотность
            double S = 1.0;   // Площадь сечения
            double T0 = 10.0; // Натяжение
            double EI = 0.1;  // Изгибная жесткость


            double alpha = T0 / (rho * S * Math.Pow(dx, 2));
            double beta = EI / (rho * S * Math.Pow(dx, 4));
            double gamma = 1.0 / (rho * S);


            int stateSize = 2 * N; // Вектор состояния

            // матрица A
            var A = new Matrix(stateSize, stateSize);
            var K = new Matrix(N, N);

            for (int i = 0; i < N; i++)
            {
                // Диагональ
                K.elem[i][i] = -2.0 * alpha - 6.0 * beta;

                // Соседние узлы
                if (i > 0)
                {
                    K.elem[i][i - 1] = alpha + 4.0 * beta;
                }
                if (i < N - 1)
                {
                    K.elem[i][i + 1] = alpha + 4.0 * beta;
                }

                // Узлы через один
                if (i > 1)
                {
                    K.elem[i][i - 2] = -beta;
                }
                if (i < N - 2)
                {
                    K.elem[i][i + 2] = -beta;
                }
            }

            for (int i = 0; i < N; i++)
            {
                A.elem[i][N + i] = 1.0; // Блок I
                for (int j = 0; j < N; j++)
                {
                    A.elem[N + i][j] = K.elem[i][j]; // Блок K
                }
            }

            int m = 0;
            double normAdt = 0.0;
            for (int i = 0; i < stateSize; i++)
            {
                double rowSum = 0.0;
                for (int j = 0; j < stateSize; j++)
                    rowSum += Math.Abs(A.elem[i][j]);
                normAdt = Math.Max(normAdt, rowSum);
            }
            normAdt *= dt;
            while (normAdt / (1 << m) > 0.5) m++;

            double dts = dt / (1 << m);
            var Phi = Matrix.BuildI(stateSize);
            var term = Matrix.BuildI(stateSize);
            for (int k = 1; k <= 12; k++)
            {
                term = term.Multiply(A) * dts;
                term = term * (1.0 / k);
                Phi = Phi + term;
            }
            for (int sq = 0; sq < m; sq++)
                Phi = Phi.Multiply(Phi);

            int[] sensorNodes = { N / 2 - 1, N / 4 - 1 }; // узлы в середине и в 1/4
            int numSensors = sensorNodes.Length;
            var H = new Matrix(numSensors, stateSize);
            for (int s = 0; s < numSensors; s++)
                H.elem[s][sensorNodes[s]] = 1.0;

            var B = new Matrix(stateSize, 1); // Управления нет
            var G = Matrix.BuildI(stateSize); // Шум действует на все состояния напрямую

            // Ковариация шума процесса Q
            var Q = Matrix.BuildI(stateSize) * 1e-6;

            // Ковариация шума измерений R
            var R = Matrix.BuildI(numSensors) * 0.01;

            // Начальная ковариация P
            var P = Matrix.BuildI(stateSize) * 10.0;

            // Начальное состояние 
            var x0 = new List<double>(new double[stateSize]);

            var esrcf = new eSRCF(Phi, B, G, H, Q, R, P, x0);
            var kf = new global::KalmanFilter.KalmanFilter(Phi, B, G, H, Q, R, P, new List<double>(x0));


            Random rng = new Random(42);
            var xTrue = new List<double>(new double[stateSize]);

            // Зададим начальное возмущение струны (синусоида)
            for (int i = 0; i < N; i++)
            {
                double x_pos = (i + 1) * dx;
                xTrue[i] = Math.Sin(Math.PI * x_pos / L); // Начальная форма
            }

            Console.WriteLine("t\tИстина(центр)\t\tИзмерение\t\tKF(центр)\t\teSRCF(центр)");

            int steps = 200;
            double sqKf = 0, sqE = 0, sqMeas = 0, sqSignal = 0, maxDiff = 0;
            int center = sensorNodes[0];

            for (int step = 0; step < steps; step++)
            {
                // Эволюция истины
                xTrue = Phi.Multiply(xTrue);

                // Генерация измерений с шумом
                var z = new List<double>();
                for (int s = 0; s < numSensors; s++)
                {
                    double measurement = xTrue[sensorNodes[s]] + NextGaussian(rng) * Math.Sqrt(R.elem[s][s]);
                    z.Add(measurement);
                }

                // Шаг фильтров. Update у eSRCF делает коррекцию и предсказание за один вызов,
                // поэтому KF повторяет тот же порядок: Correction, затем Predict.
                // Обе оценки после этого — прогноз на следующий шаг.
                kf.Correction(z);
                kf.Predict();
                esrcf.Update(z);

                var xTrueNext = Phi.Multiply(xTrue); // истина на следующем шаге
                var xKf = kf.StateEstimate;
                var xE = esrcf.StateEstimate;

                double truth = xTrueNext[center];
                sqKf += Math.Pow(xKf[center] - truth, 2);
                sqE += Math.Pow(xE[center] - truth, 2);
                sqMeas += Math.Pow(z[0] - xTrue[center], 2); // ошибка сырого измерения
                sqSignal += truth * truth;
                for (int i = 0; i < stateSize; i++)
                    maxDiff = Math.Max(maxDiff, Math.Abs(xKf[i] - xE[i]));

                if (step % 20 == 0)
                    Console.WriteLine($"{step * dt:F2}\t{truth:F4}\t\t{z[0]:F4}\t\t{xKf[center]:F4}\t\t{xE[center]:F4}");
            }

            double rmsKf = Math.Sqrt(sqKf / steps);
            double rmsE = Math.Sqrt(sqE / steps);
            double rmsMeas = Math.Sqrt(sqMeas / steps);
            double rmsSignal = Math.Sqrt(sqSignal / steps);

            Console.WriteLine();
            Console.WriteLine($"RMS сигнала (центр)          = {rmsSignal:F4}");
            Console.WriteLine($"RMS ошибки сырого измерения = {rmsMeas:F4}  (sigma = {Math.Sqrt(R.elem[0][0]):F4})");
            Console.WriteLine($"RMS ошибки KF               = {rmsKf:F4}");
            Console.WriteLine($"RMS ошибки eSRCF            = {rmsE:F4}");
            Console.WriteLine($"max |x_kf - x_esrcf|        = {maxDiff:E2}");
            bool works = rmsKf < rmsMeas && rmsE < rmsMeas;
            Console.WriteLine(works
                ? "Вывод: оба фильтра работают — оценки точнее сырого измерения."
                : "Вывод: фильтры НЕ улучшают измерение — настройки недостаточно.");
            Console.WriteLine("Тест завершен.");
        }

        static List<double> Row(double value, int n) => Enumerable.Repeat(value, n).ToList();

        static double Factorial(int k)
        {
            double f = 1;
            for (int i = 2; i <= k; i++) f *= i;
            return f;
        }

        static double NextGaussian(Random rng)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }
    }
}
