using System.Diagnostics;

namespace NameGeneratorNN;

class Program
{
    static void Main(string[] args)
    {
        CreateFilteredDataset("forenames.csv", "forenames_filtered.csv");
        Console.WriteLine("Filtered dataset created.");

        Stopwatch stopwatch = Stopwatch.StartNew();

        const string dataPath = "forenames_filtered.csv"; // Use filtered dataset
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


    static void CreateFilteredDataset(string inputPath, string outputPath)
    {
        Console.WriteLine($"Creating filtered dataset from {inputPath}...");
        
        int totalRows = 0;
        int validRows = 0;
        
        using (var reader = new StreamReader(inputPath))
        using (var writer = new StreamWriter(outputPath))
        {
            // Read and write header
            var header = reader.ReadLine();
            if (header != null)
            {
                writer.WriteLine(header);
            }
            
            // Process each line
            while (!reader.EndOfStream)
            {
                var line = reader.ReadLine();
                if (line == null) continue;
                
                totalRows++;
                
                var parts = line.Split(',');
                if (parts.Length < 4) continue;
                
                var name = parts[0];
                var countStr = parts[3];
                
                // Skip empty names
                if (string.IsNullOrWhiteSpace(name)) continue;
                
                // Check if name contains only A-Z, a-z
                if (!name.All(c => (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))) continue;
                
                // Check count
                if (int.TryParse(countStr, out int count) && count >= 100)
                {
                    writer.WriteLine(line);
                    validRows++;
                }
                
                // Progress indicator
                if (totalRows % 500000 == 0)
                {
                    Console.WriteLine($"Processed {totalRows:N0} rows, kept {validRows:N0} valid rows...");
                }
            }
        }
        
        Console.WriteLine($"\nFiltering complete!");
        Console.WriteLine($"Total rows processed: {totalRows:N0}");
        Console.WriteLine($"Valid rows kept: {validRows:N0}");
        Console.WriteLine($"Rows filtered out: {(totalRows - validRows):N0}");
        Console.WriteLine($"Output saved to: {outputPath}");
    }
}
