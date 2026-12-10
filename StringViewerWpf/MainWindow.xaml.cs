using System;
using System.Collections.Generic;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;
using SharpGL;
using SharpGL.WPF;

namespace StringViewerWpf
{
    public partial class MainWindow : Window
    {
        private readonly List<(string Label, string Default, Func<string, double> Parse)> fieldDefs =
            new List<(string, string, Func<string, double>)>
            {
                ("Число узлов N", "10", s => ClampInt(s, 2, 200)),
                ("Шаг времени dt, с", "0.01", s => ParseDouble(s, 0.01)),
                ("Натяжение T₀", "10", s => ParseDouble(s, 10.0)),
                ("Изгибная жёсткость EI", "0.1", s => ParseDouble(s, 0.1)),
                ("σ шума измерения", "0.1", s => ParseDouble(s, 0.1)),
                ("Q (ков. шума процесса)", "1e-6", s => ParseDouble(s, 1e-6)),
                ("P₀ (нач. ковариация)", "10", s => ParseDouble(s, 10.0)),
                ("Затухание δ, 1/с", "0", s => ParseDouble(s, 0.0)),
                ("Кадров в секунду", "50", s => ClampInt(s, 1, 120)),
            };

        private readonly Dictionary<string, TextBox> fields = new Dictionary<string, TextBox>();

        private StringSimulator sim;
        private DispatcherTimer timer;

        public MainWindow()
        {
            InitializeComponent();
            BuildFields();
        }

        private void BuildFields()
        {
            foreach (var (label, def, _) in fieldDefs)
            {
                var panel = new StackPanel { Margin = new Thickness(0, 0, 0, 6) };
                panel.Children.Add(new TextBlock { Text = label });
                var box = new TextBox { Text = def, Margin = new Thickness(0, 2, 0, 0) };
                panel.Children.Add(box);
                fields[label] = box;
                FieldsPanel.Children.Add(panel);
            }
        }

        private static double ParseDouble(string s, double fallback) =>
            double.TryParse(s.Replace(",", "."),
                System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out double v)
                ? v : fallback;

        private static double ClampInt(string s, int min, int max)
        {
            int v = (int)ParseDouble(s, min);
            return Math.Max(min, Math.Min(max, v));
        }

        private double Field(string label) => ParseDouble(fields[label].Text, 0.0);

        private StringSimConfig ReadConfig()
        {
            int N = (int)Field("Число узлов N");
            int fps = (int)Field("Кадров в секунду");
            return new StringSimConfig
            {
                N = N,
                dt = Field("Шаг времени dt, с"),
                T0 = Field("Натяжение T₀"),
                EI = Field("Изгибная жёсткость EI"),
                Sigma = Field("σ шума измерения"),
                Qdiag = Field("Q (ков. шума процесса)"),
                P0 = Field("P₀ (нач. ковариация)"),
                Damping = Field("Затухание δ, 1/с"),
                Shape = (InitialShape)ShapeCombo.SelectedIndex,
                SensorNodes = DefaultSensors(N),
                Seed = 42,
            };
        }

        // датчики примерно в 1/2 и 1/4 струны
        private static int[] DefaultSensors(int N) =>
            new[] { Math.Max(0, N / 2 - 1), Math.Max(0, N / 4 - 1) };

        private void RunButton_Click(object sender, RoutedEventArgs e)
        {
            try
            {
                var cfg = ReadConfig();
                sim = new StringSimulator(cfg);

                int fps = (int)Field("Кадров в секунду");
                timer?.Stop();
                timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(1000.0 / fps) };
                timer.Tick += Timer_Tick;
                timer.Start();

                RunButton.IsEnabled = false;
                PauseButton.IsEnabled = true;
                ResetButton.IsEnabled = true;
                UpdateStatus();
            }
            catch (Exception ex)
            {
                StatusText.Text = "Ошибка: " + ex.Message;
            }
        }

        private void Timer_Tick(object sender, EventArgs e)
        {
            if (sim == null) return;
            sim.Step();
            UpdateStatus();
            GlControl.DoRender();
        }

        private void PauseButton_Click(object sender, RoutedEventArgs e)
        {
            if (timer == null) return;
            if (timer.IsEnabled) timer.Stop(); else timer.Start();
        }

        private void ResetButton_Click(object sender, RoutedEventArgs e)
        {
            timer?.Stop();
            sim = null;
            RunButton.IsEnabled = true;
            PauseButton.IsEnabled = false;
            ResetButton.IsEnabled = false;
            StatusText.Text = "Задайте параметры и нажмите «Запустить».";
            GlControl.InvalidateVisual();
        }

        private void UpdateStatus()
        {
            StatusText.Text =
                $"t = {sim.Time:F2} с, шаг {sim.StepCount}\n" +
                $"RMS сигнала          = {sim.RmsSignal:F4}\n" +
                $"RMS измерения        = {sim.RmsMeasurement:F4}\n" +
                $"RMS ошибки KF        = {sim.RmsKf:F4}\n" +
                $"RMS ошибки eSRCF     = {sim.RmsEsrcf:F4}";
        }

        private void GlControl_OpenGLDraw(object sender, OpenGLRoutedEventArgs args)
        {
            OpenGL gl = args.OpenGL;
            gl.ClearColor(1f, 1f, 1f, 1f);
            gl.Clear(OpenGL.GL_COLOR_BUFFER_BIT | OpenGL.GL_DEPTH_BUFFER_BIT);
            gl.MatrixMode(OpenGL.GL_PROJECTION);
            gl.LoadIdentity();
            gl.Ortho(-0.05, 1.05, -2.0, 2.0, -1.0, 1.0);
            gl.MatrixMode(OpenGL.GL_MODELVIEW);
            gl.LoadIdentity();

            if (sim == null) return;

            double dx = sim.Config.L / (sim.Config.N + 1);

            DrawNodes(gl, sim.TruthNodes, dx, 0.1f, 0.2f, 1.0f);        // истина — синяя
            DrawNodes(gl, sim.EstimateKf, dx, 1.0f, 0.15f, 0.15f);      // KF — красная
            DrawNodes(gl, sim.EstimateEsrcf, dx, 0.1f, 0.7f, 0.2f);     // eSRCF — зелёная

            // измерения
            gl.Color(0f, 0f, 0f);
            gl.PointSize(10f);
            gl.Begin(OpenGL.GL_POINTS);
            for (int s = 0; s < sim.Config.SensorNodes.Length; s++)
                gl.Vertex((sim.Config.SensorNodes[s] + 1) * dx, sim.Measurements[s], 0.0);
            gl.End();
        }

        private static void DrawNodes(OpenGL gl, double[] nodes, double dx, float r, float g, float b)
        {
            gl.Color(r, g, b);
            gl.LineWidth(2.5f);
            gl.Begin(OpenGL.GL_LINE_STRIP);
            gl.Vertex(0.0, 0.0, 0.0);
            for (int i = 0; i < nodes.Length; i++)
                gl.Vertex((i + 1) * dx, nodes[i], 0.0);
            gl.Vertex(1.0, 0.0, 0.0);
            gl.End();
        }
    }
}
