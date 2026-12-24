classdef LogarithmValue < nuga.validations.OracleValue
    %LOGARITHMVALUE Truth for a rotor logarithm (port of harness.LogarithmValue).
    %   The principal logarithm Target when it exists ([] otherwise: the actual generator is
    %   scored by the exponential residual |exp(G) - rotor| / |rotor|, with G the actual matrix
    %   times ToGenerator when given).

    properties (SetAccess = protected)
        Rotor           % nuga.validations.DDMatrix
        Target          % nuga.validations.DDMatrix or [] (None)
        ToGenerator     % nuga.validations.DDMatrix or [] (None)
    end

    methods
        function obj = LogarithmValue(rotor, target, toGenerator)
            %LOGARITHMVALUE LogarithmValue(rotor, target, toGenerator), [] for None.
            obj.Rotor = rotor;
            obj.Target = target;
            obj.ToGenerator = toGenerator;
        end

        function s = compare(obj, actual)
            %COMPARE Relative distance to Target, or the exponential residual.
            if ~isa(actual, 'nuga.validations.MatrixValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            if ~isempty(obj.Target)
                s = nuga.validations.Score(nuga.validations.DDMatrix.relativeDistance(actual.Matrix, obj.Target));
                return;
            end
            if isempty(obj.ToGenerator)
                generator = actual.Matrix;
            else
                generator = actual.Matrix * obj.ToGenerator;
            end
            s = nuga.validations.Score(nuga.validations.DDMatrix.relativeDistance( ...
                nuga.validations.DDMatrix.exp(generator), obj.Rotor));
        end

        function d = distance(obj, perturbedTruth)
            %DISTANCE Relative distance of the principal logarithms (NaN when either is missing).
            if isa(perturbedTruth, 'nuga.validations.LogarithmValue') && ~isempty(perturbedTruth.Target) ...
                    && ~isempty(obj.Target)
                d = nuga.validations.DDMatrix.relativeDistance(perturbedTruth.Target, obj.Target);
            else
                d = NaN;
            end
        end

        function s = describe(obj)
            %DESCRIBE 'logarithm (exponential residual)' or 'principal logarithm <matrix>'.
            if isempty(obj.Target)
                s = 'logarithm (exponential residual)';
            else
                s = ['principal logarithm ', obj.Target.toString()];
            end
        end
    end
end
