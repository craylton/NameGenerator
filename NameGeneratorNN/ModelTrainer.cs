using Microsoft.ML;

namespace NameGeneratorNN;

public class ModelTrainer
{
    private readonly NameRNN _model;
    private readonly DataProcessor _dataProcessor;
    private readonly MLContext _mlContext;

    public ModelTrainer(NameRNN model, DataProcessor dataProcessor, double learningRate)
    {
        _model = model;
        _dataProcessor = dataProcessor;
        _mlContext = new MLContext(seed: 42);
    }

    public void Train(int epochs)
    {
        Console.WriteLine("Preparing training data...");
        var trainingData = _mlContext.Data.LoadFromEnumerable(_dataProcessor.TrainingData);
        
        Console.WriteLine($"Training on {_dataProcessor.TrainingData.Count} samples...");
        _model.Train(trainingData);
        
        Console.WriteLine("Training complete!");
    }
}
