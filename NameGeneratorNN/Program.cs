using System.Diagnostics;

namespace NameGeneratorNN;

class Program
{
    static void Main(string[] args)
    {
        Stopwatch stopwatch = Stopwatch.StartNew();

        const string dataPath = "names.txt"; // Text file with one name per line
        const int hiddenSize = 64;
        const int numLayers = 4;
        const int epochs = 100;
        const double learningRate = 0.001;

        var dataProcessor = new DataProcessor(dataPath);
        var model = new NameRNN(dataProcessor.VocabSize, hiddenSize, numLayers);
        var trainer = new ModelTrainer(model, dataProcessor, learningRate);

        trainer.Train(epochs);

        var generator = new NameGenerator(model, dataProcessor);

        Console.WriteLine("\nGenerating names:");
        for (int i = 0; i < 10; i++)
        {
            var name = generator.GenerateName();
            Console.WriteLine(name);
        }

        stopwatch.Stop();
        Console.WriteLine($"\nTotal execution time: {stopwatch.Elapsed.TotalSeconds:N2} seconds");
    }
}
