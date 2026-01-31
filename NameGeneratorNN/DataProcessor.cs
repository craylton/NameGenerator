using Microsoft.ML;
using Microsoft.ML.Data;

namespace NameGeneratorNN;

public class CharSequence
{
    [LoadColumn(0)]
    public string Context { get; set; } = string.Empty;

    [LoadColumn(1)]
    public string NextChar { get; set; } = string.Empty;
}

public class CharPrediction
{
    [ColumnName("PredictedLabel")]
    public string PredictedChar { get; set; } = string.Empty;

    [ColumnName("Score")]
    public float[] Scores { get; set; } = Array.Empty<float>();
}

public class DataProcessor
{
    private readonly List<string> _names;
    private readonly Dictionary<char, int> _charToIndex;
    private readonly Dictionary<int, char> _indexToChar;
    private readonly List<CharSequence> _trainingData;
    
    public int VocabSize => _charToIndex.Count;
    public char StartToken => '<';
    public char EndToken => '>';
    public int ContextLength { get; } = 3;
    public List<CharSequence> TrainingData => _trainingData;
    public List<string> Names => _names;

    public DataProcessor(string filePath)
    {
        _names = LoadNames(filePath);
        (_charToIndex, _indexToChar) = BuildVocabulary(_names);
        _trainingData = BuildTrainingData();
    }

    private List<string> LoadNames(string filePath)
    {
        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException($"Data file not found: {filePath}");
        }
        
        var lines = File.ReadAllLines(filePath);
        var names = new List<string>();
        
        // Skip header row
        for (int i = 1; i < lines.Length; i++)
        {
            var line = lines[i];
            if (string.IsNullOrWhiteSpace(line))
                continue;
                
            // Parse CSV - extract first column (forename)
            var firstCommaIndex = line.IndexOf(',');
            if (firstCommaIndex <= 0)
                continue;
                
            var name = line.Substring(0, firstCommaIndex).Trim().ToLower();
            
            // Skip empty names
            if (string.IsNullOrWhiteSpace(name))
                continue;
            
            // Skip names with non-Roman alphabet characters
            if (!IsRomanAlphabetOnly(name))
                continue;
                
            names.Add(name);
        }
        
        return names;
    }
    
    private bool IsRomanAlphabetOnly(string text)
    {
        foreach (char c in text)
        {
            // Allow lowercase a-z letters only
            if (c < 'a' || c > 'z')
                return false;
        }
        return true;
    }

    private (Dictionary<char, int>, Dictionary<int, char>) BuildVocabulary(List<string> names)
    {
        var chars = new HashSet<char> { StartToken, EndToken };
        
        foreach (var name in names)
        {
            foreach (var c in name)
            {
                chars.Add(c);
            }
        }

        var charToIndex = chars.OrderBy(c => c).Select((c, i) => (c, i)).ToDictionary(x => x.c, x => x.i);
        var indexToChar = charToIndex.ToDictionary(kvp => kvp.Value, kvp => kvp.Key);
        
        return (charToIndex, indexToChar);
    }

    private List<CharSequence> BuildTrainingData()
    {
        var data = new List<CharSequence>();
        
        foreach (var name in _names)
        {
            var fullName = StartToken + name + EndToken;
            
            for (int i = 0; i < fullName.Length - 1; i++)
            {
                var start = Math.Max(0, i - ContextLength + 1);
                var context = fullName.Substring(start, i - start + 1);
                var nextChar = fullName[i + 1].ToString();
                
                data.Add(new CharSequence { Context = context, NextChar = nextChar });
            }
        }
        
        return data;
    }

    public int CharToIndex(char c) => _charToIndex.TryGetValue(c, out var idx) ? idx : -1;
    public char IndexToChar(int index) => _indexToChar.TryGetValue(index, out var c) ? c : '\0';
}
