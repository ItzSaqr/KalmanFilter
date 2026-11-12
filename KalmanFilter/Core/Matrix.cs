using System;
using System.CodeDom;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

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

        public static Matrix BuildIdentity(int size)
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
    }
}
