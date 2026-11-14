using System;
using System.CodeDom;
using System.Collections.Generic;

namespace KalmanFilter.Core
{
    public class Matrix
    {
        public int rows;
        public int cols;

        public List<List<double>> elem;
        public Matrix(int rows, int cols)
        {
            this.rows = rows;
            this.cols = cols;

            elem = new List<List<double>>();

            for (int i = 0; i < rows; i++)
            {
                List<double> row = new List<double>();
                for (int j = 0; j < cols; j++)
                {
                    row.Add(0);
                }
                elem.Add(row);
            }
        }

        public Matrix(List<List<double>> elem)
        {
            this.rows = elem.Count;
            this.cols = elem[0].Count;
            this.elem = elem;
        }

        // создание матриц из вектора-столбца
        public Matrix(List<double> vector)
        {
            this.rows = vector.Count;
            this.cols = 1;
            this.elem = new List<List<double>>();
            for (int i = 0; i < rows; i++)
            {
                this.elem.Add(new List<double> { vector[i] });
            }
        }

        // умножение "строка на столбец"
        public Matrix Multiply(Matrix other)
        {
            if (other == null) throw new ArgumentNullException(nameof(other));

            if (this.cols != other.rows) throw new ArgumentException($"Cannot multiply {this.rows}×{this.cols} by {other.rows}×{other.cols}.", nameof(other));

            var result = new List<List<double>>(this.rows);
            for (int i = 0; i < this.rows; i++)
            {
                var row = new List<double>(other.cols);
                for (int j = 0; j < other.cols; j++)
                {
                    double sum = 0;
                    for (int k = 0; k < this.cols; k++)
                        sum += this.elem[i][k] * other.elem[k][j];
                    row.Add(sum);
                }
                result.Add(row);
            }
            return new Matrix(result);
        }

        public List<double> Multiply(List<double> vector)
        {
            if (vector == null) throw new ArgumentNullException(nameof(vector));

            if (this.cols != vector.Count) throw new ArgumentException($"Cannot multiply {this.rows}×{this.cols} matrix by vector of length {vector.Count}.", nameof(vector));

            var result = new List<double>(this.rows);
            for (int i = 0; i < this.rows; i++)
            {
                double sum = 0;
                for (int j = 0; j < this.cols; j++)
                    sum += this.elem[i][j] * vector[j];
                result.Add(sum);
            }
            return result;
        }

        public Matrix Transpose()
        {
            var result = new List<List<double>>(this.cols);
            for (int i = 0; i < this.cols; i++)
            {
                var row = new List<double>(this.rows);
                for (int j = 0; j < this.rows; j++)
                {
                    row.Add(this.elem[j][i]);
                }
                result.Add(row);
            }
            return new Matrix(result);
        }

        // обратная матрица методом LU-разложения с выбором главного элемента
        public Matrix Inverse()
        {
            if (rows != cols)
                throw new Exception("Only square matrices can be inverted.");

            int n = rows;

            var a = new double[n][];
            for (int i = 0; i < n; i++)
            {
                a[i] = new double[n];
                for (int j = 0; j < n; j++)
                    a[i][j] = elem[i][j];
            }

            var perm = new int[n];
            for (int i = 0; i < n; i++) perm[i] = i;

            for (int k = 0; k < n; k++)
            {
                int pivot = k;
                for (int i = k + 1; i < n; i++)
                    if (Math.Abs(a[i][k]) > Math.Abs(a[pivot][k]))
                        pivot = i;

                if (Math.Abs(a[pivot][k]) < 1e-12)
                    throw new Exception("Matrix is singular or near-singular, cannot invert.");

                if (pivot != k)
                {
                    var tmp = a[k]; a[k] = a[pivot]; a[pivot] = tmp;
                    int t = perm[k]; perm[k] = perm[pivot]; perm[pivot] = t;
                }

                for (int i = k + 1; i < n; i++)
                {
                    a[i][k] /= a[k][k];
                    for (int j = k + 1; j < n; j++)
                        a[i][j] -= a[i][k] * a[k][j];
                }
            }

            var inv = new List<List<double>>(n);
            for (int i = 0; i < n; i++)
            {
                var row = new List<double>(n);
                for (int j = 0; j < n; j++) row.Add(0);
                inv.Add(row);
            }

            for (int col = 0; col < n; col++)
            {
                var y = new double[n];
                for (int i = 0; i < n; i++)
                    y[i] = (perm[i] == col) ? 1.0 : 0.0;

                for (int i = 0; i < n; i++)
                    for (int j = 0; j < i; j++)
                        y[i] -= a[i][j] * y[j];

                for (int i = n - 1; i >= 0; i--)
                {
                    for (int j = i + 1; j < n; j++)
                        y[i] -= a[i][j] * y[j];
                    y[i] /= a[i][i];
                }

                for (int i = 0; i < n; i++)
                    inv[i][col] = y[i];
            }

            return new Matrix(inv);
        }

        public static Matrix BuildI(int size)
        {
            var result = new List<List<double>>(size);
            for (int i = 0; i < size; i++)
            {
                var row = new List<double>(size);
                for (int j = 0; j < size; j++)
                {
                    row.Add(i == j ? 1.0 : 0.0);
                }
                result.Add(row);
            }
            return new Matrix(result);
        }

        public static Matrix operator +(Matrix left, Matrix right)
        {
            if (left.rows != right.rows || left.cols != right.cols)
            {
                throw new Exception("Matrix dimensions do not match for addition.");
            }
            List<List<double>> result = new List<List<double>>();
            for (int i = 0; i < left.rows; i++)
            {
                List<double> row = new List<double>();
                for (int j = 0; j < left.cols; j++)
                {
                    row.Add(left.elem[i][j] + right.elem[i][j]);
                }
                result.Add(row);
            }
            return new Matrix(result);
        }

        public static Matrix operator -(Matrix left, Matrix right)
        {
            if (left.rows != right.rows || left.cols != right.cols)
            {
                throw new Exception("Matrix dimensions do not match for subtraction.");
            }
            List<List<double>> result = new List<List<double>>();
            for (int i = 0; i < left.rows; i++)
            {
                List<double> row = new List<double>();
                for (int j = 0; j < left.cols; j++)
                {
                    row.Add(left.elem[i][j] - right.elem[i][j]);
                }
                result.Add(row);
            }
            return new Matrix(result);
        }

        // умножение поэлементно
        public static Matrix operator *(Matrix left, Matrix right)
        {
            if (left.rows != right.rows && left.cols != right.cols)
            {
                throw new Exception("Matrix dimensions do not match for multiplication.");
            }
            List<List<double>> result = new List<List<double>>();
            for (int i = 0; i < left.rows; i++)
            {
                List<double> row = new List<double>();
                for (int j = 0; j < left.cols; j++)
                {
                    row.Add(left.elem[i][j] * right.elem[i][j]);
                }
                result.Add(row);
            }
            return new Matrix(result);
        }

        public static Matrix operator *(Matrix left, double scalar)
        {
            List<List<double>> result = new List<List<double>>();
            for (int i = 0; i < left.rows; i++)
            {
                List<double> row = new List<double>();
                for (int j = 0; j < left.cols; j++)
                {
                    row.Add(left.elem[i][j] * scalar);
                }
                result.Add(row);
            }
            return new Matrix(result);
        }

        public static Matrix operator *(double scalar, Matrix right)
        {
            List<List<double>> result = new List<List<double>>();
            for (int i = 0; i < right.rows; i++)
            {
                List<double> row = new List<double>();
                for (int j = 0; j < right.cols; j++)
                {
                    row.Add(right.elem[i][j] * scalar);
                }
                result.Add(row);
            }
            return new Matrix(result);
        }

        // Алгоритм Хаусхолдера, после выполнения вернет R
        public Matrix QrDecomposition() 
        {
            var copy = new List<List<double>>(rows);
            for (int i = 0; i < rows; i++)
                copy.Add(new List<double>(elem[i]));

            Matrix A = new Matrix(copy);

            int m = rows, n = cols;

            for (int j = 0; j < Math.Min(n,m); j++)
            {
                double norm = 0;
                for (int i = j; i < m; i++) norm += A.elem[i][j] * A.elem[i][j];
                norm = Math.Sqrt(norm);

                if (A.elem[j][j] < 0) norm = -norm; // в формуле sign
                
                List<double> u = new List<double>(new double[m]);
                List<double> v = new List<double>(new double[m]);

                for (int i = 0; i < m; i++) // формируем вектор u
                {
                    if (i < j)
                        u[i] = 0;
                    else if (i == j)
                        u[i] = A.elem[i][j] + norm;
                    else
                        u[i] = A.elem[i][j];
                }

                double u_norm = 0;
                for (int i = j; i < m; i++) u_norm += u[i] * u[i];
                u_norm = Math.Sqrt(u_norm);
                
                if (u_norm < 1e-13) continue; // если норма вектора u слишком мала, пропускаем итерацию

                for (int i = 0; i < m; i++) // формируем вектор v
                {
                    v[i] = u[i] / u_norm;
                }

                for (int k = j; k < n; k++)
                {
                    double dot = 0;
                    for (int i = 0; i < rows; i++) dot += v[i] * A.elem[i][k];
                    for (int i = 0; i < rows; i++) A.elem[i][k] -= 2 * v[i] * dot;
                }
            }

            return A;
        }

        // Разложение Холецкого (LLt), возвращает нижнюю треугольную матрицу L, такую что A = LLt
        public Matrix LLtDecomposition()
        {
            if (rows != cols) throw new ArgumentException("Матрица должна быть квадратной.");

            var copy = new List<List<double>>(rows);
            for (int i = 0; i < rows; i++)
                copy.Add(new List<double>(elem[i]));

            Matrix A = new Matrix(copy);
            int n = A.rows;

            for (int i = 0; i < n; i++)
            {
                double sum = 0;
                for (int k = 0; k < i; k++)
                    sum += A.elem[i][k] * A.elem[i][k];

                double d = A.elem[i][i] - sum;
                if (d <= 0) throw new InvalidOperationException("Матрица не положительно определена.");
                A.elem[i][i] = Math.Sqrt(d);

                for (int j = i + 1; j < n; j++)
                {
                    sum = 0;
                    for (int k = 0; k < i; k++)
                        sum += A.elem[j][k] * A.elem[i][k];
                    A.elem[j][i] = (A.elem[j][i] - sum) / A.elem[i][i];
                }
            }

            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++)
                    A.elem[i][j] = 0;

            return A;
        }

        // Решение L·x = b для нижней треугольной матрицы L
        public List<double> SolveLowerTriangular(List<double> b)
        {
            if (rows != cols) throw new ArgumentException("Матрица должна быть квадратной.");
            if (b.Count != rows) throw new ArgumentException("Размер вектора не совпадает с матрицей.");

            var x = new List<double>(new double[rows]);
            for (int i = 0; i < rows; i++)
            {
                double sum = b[i];
                for (int k = 0; k < i; k++)
                    sum -= elem[i][k] * x[k];
                if (Math.Abs(elem[i][i]) < 1e-13)
                    throw new InvalidOperationException("Нулевой диагональный элемент.");
                x[i] = sum / elem[i][i];
            }
            return x;
        }

        // Решение U·x = b для верхней треугольной матрицы U
        public List<double> SolveUpperTriangular(List<double> b)
        {
            if (rows != cols) throw new ArgumentException("Матрица должна быть квадратной.");
            if (b.Count != rows) throw new ArgumentException("Размер вектора не совпадает с матрицей.");

            var x = new List<double>(new double[rows]);
            for (int i = rows - 1; i >= 0; i--)
            {
                double sum = b[i];
                for (int k = i + 1; k < cols; k++)
                    sum -= elem[i][k] * x[k];
                if (Math.Abs(elem[i][i]) < 1e-13)
                    throw new InvalidOperationException("Нулевой диагональный элемент.");
                x[i] = sum / elem[i][i];
            }
            return x;
        }

        // Горизонтальная склейка матриц [A | B]; Число строк должно совпадать
        public static Matrix HorizontalConcatenation(Matrix A, Matrix B)
        {
            if (A.rows != B.rows)
                throw new ArgumentException("Matrices must have the same number of rows for horizontal concatenation.");
            var result = new List<List<double>>(A.rows);
            for (int i = 0; i < A.rows; i++)
            {
                var row = new List<double>(A.cols + B.cols);
                row.AddRange(A.elem[i]);
                row.AddRange(B.elem[i]);
                result.Add(row);
            }
            return new Matrix(result);
        }

        // Вертикальная склейка матриц [A ; B]; Число столбцов должно совпадать
        public static Matrix VerticalConcatenation(Matrix A, Matrix B)
        {
            if (A.cols != B.cols)
                throw new ArgumentException("Matrices must have the same number of columns for vertical concatenation.");
            var result = new List<List<double>>(A.rows + B.rows);
            result.AddRange(A.elem);
            result.AddRange(B.elem);
            return new Matrix(result);
        }


        public static Matrix GetSubMatrix(Matrix A, int rowStart, int rowEnd, int colStart, int colEnd)
        {
            if (rowStart < 0 || rowEnd > A.rows || colStart < 0 || colEnd > A.cols || rowStart >= rowEnd || colStart >= colEnd)
                throw new ArgumentException("Invalid submatrix indices.");
            var result = new List<List<double>>(rowEnd - rowStart);
            for (int i = rowStart; i < rowEnd; i++)
            {
                var row = new List<double>(colEnd - colStart);
                for (int j = colStart; j < colEnd; j++)
                {
                    row.Add(A.elem[i][j]);
                }
                result.Add(row);
            }
            return new Matrix(result);
        }

        public void Print()
        {
            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < cols; j++)
                {
                    Console.Write($"{elem[i][j]:F4}\t");
                }
                Console.WriteLine();
            }
        }
    }
}
