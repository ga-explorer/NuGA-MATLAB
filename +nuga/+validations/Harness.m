classdef Harness
    %HARNESS Module functions of validations/harness.py, and text helpers shared by the oracle harness.
    %   The harness itself (port of AccuracyHarness.cs) is one class per Python class:
    %   OracleValue and its subclasses (UndefinedValue, MatrixValue, ScalarValue, TextValue,
    %   ResidualValue, BladeValue, BladeListValue, SimilitudeValue, SpanValue, SpanListValue,
    %   DecisionValue, StorageValue, EigenSetValue, SubspaceListValue, InvariantListValue,
    %   EigenpairListValue, EigenpairTruthValue, LogarithmValue), Score, EigenEntry,
    %   EigenTruth, EigenOracle, ComplexDDAlgebra, OracleKernels, OracleFrame, Contestant,
    %   Operation, OperationKind, Outcome and TrialRecord. Like every oracle class they need the
    %   Symbolic Math Toolbox (nuga.validations.DD); the library does not.

    methods (Static)
        function z = czeros(n, m)
            %CZEROS n x m complex DD zeros (a sym matrix).
            z = sym(zeros(n, m));
        end

        function c = mean(values)
            %MEAN Mean of complex doubles (Python _mean: sum(values, 0j) / len(values)).
            c = complex(sum(values) / numel(values));
        end

        function s = typeMismatch(actual)
            %TYPEMISMATCH Score(Inf, 'unexpected output type <class>') (Python _type_mismatch).
            s = nuga.validations.Score(Inf, sprintf('unexpected output type %s', nuga.validations.Harness.shortName(actual)));
        end
    end

    methods (Static, Hidden)
        function s = shortName(x)
            %SHORTNAME Class name without the package prefix; 'NoneType' for [] (Python type(x).__name__).
            if isnumeric(x) && isempty(x)
                s = 'NoneType';
                return;
            end
            s = class(x);
            s = s(find(s == '.', 1, 'last') + 1:end);
        end

        function s = pyBool(tf)
            %PYBOOL 'True' / 'False'.
            if tf
                s = 'True';
            else
                s = 'False';
            end
        end

        function s = formatG(x, precision)
            %FORMATG Python f'{x:.<precision>g}' (inf, -inf and nan in lower case).
            if isnan(x)
                s = 'nan';
            elseif isinf(x)
                if x > 0
                    s = 'inf';
                else
                    s = '-inf';
                end
            else
                s = sprintf(sprintf('%%.%dg', precision), x);
            end
        end

        function s = exceptionText(ME)
            %EXCEPTIONTEXT Python f'{type(e).__name__}: {e}' for a MATLAB error.
            %   nuga:ValueError -> 'ValueError: <message>'; other identifiers are kept whole
            %   ('MATLAB:badsubscript: ...'); an error without identifier gives 'Error: ...'.
            id = ME.identifier;
            if startsWith(id, 'nuga:')
                name = id(6:end);
            elseif isempty(id)
                name = 'Error';
            else
                name = id;
            end
            s = sprintf('%s: %s', name, ME.message);
        end
    end
end
