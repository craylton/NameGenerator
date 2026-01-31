using Microsoft.ML;
using Microsoft.ML.Data;

namespace NameGeneratorNN;

public class NameRNN
{
    private readonly MLContext _mlContext;
    private ITransformer? _model;
    private readonly int _vocabSize;

    public NameRNN(int vocabSize, int hiddenSize, int numLayers)
    {
        _mlContext = new MLContext(seed: 42);
        _vocabSize = vocabSize;
    }

    public void Train(IDataView trainingData)
    {
        var pipeline = _mlContext.Transforms.Conversion.MapValueToKey("Label", "NextChar")
            .Append(_mlContext.Transforms.Text.FeaturizeText("Features", "Context"))
            .Append(_mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy())
            .Append(_mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

        _model = pipeline.Fit(trainingData);
    }

    public PredictionEngine<CharSequence, CharPrediction> GetPredictionEngine()
    {
        if (_model == null)
            throw new InvalidOperationException("Model must be trained before creating prediction engine");
            
        return _mlContext.Model.CreatePredictionEngine<CharSequence, CharPrediction>(_model);
    }

    public string[] GetLabelNames()
    {
        if (_model == null)
            throw new InvalidOperationException("Model must be trained before getting label names");

        // Get the output schema from a dummy data view
        var dummyData = _mlContext.Data.LoadFromEnumerable(new List<CharSequence> { new CharSequence { Context = "<", NextChar = "a" } });
        var transformedData = _model.Transform(dummyData);
        var schema = transformedData.Schema;
        
        // Look for the Label column which has the key values metadata
        var labelColumn = schema.GetColumnOrNull("Label");
        if (labelColumn == null)
            throw new InvalidOperationException("Could not find Label column");

        VBuffer<ReadOnlyMemory<char>> keyValues = default;
        labelColumn.Value.GetKeyValues(ref keyValues);
        
        // Convert VBuffer to string array
        var labels = new string[keyValues.Length];
        var values = keyValues.GetValues();
        for (int i = 0; i < values.Length; i++)
        {
            labels[i] = values[i].ToString();
        }
        
        return labels;
    }
}
