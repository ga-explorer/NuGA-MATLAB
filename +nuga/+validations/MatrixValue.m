classdef MatrixValue < nuga.validations.OracleValue
    %MATRIXVALUE A matrix or n x 1 vector compared normwise (port of harness.MatrixValue).
    %   Error |A - T|_F / |T|_F, or |A - T|_F / NaturalScale when NaturalScale > 0.

    properties (SetAccess = protected)
        Matrix          % nuga.validations.DDMatrix
        NaturalScale    % double (NaN: relative to the truth)
    end

    properties (Hidden, Transient, SetAccess = protected)
        NormCache = []      % double |Matrix|_F, computed once (the truth is compared many times)
    end

    methods
        function obj = MatrixValue(matrix, naturalScale)
            %MATRIXVALUE MatrixValue(matrix, naturalScale = NaN).
            if nargin < 2
                naturalScale = NaN;
            end
            obj.Matrix = matrix;
            obj.NaturalScale = double(naturalScale);
        end

        function s = compare(obj, actual)
            %COMPARE Normwise distance; structural for another type, another shape or non-finite entries.
            if ~isa(actual, 'nuga.validations.MatrixValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            a = actual.Matrix;
            if a.Rows ~= obj.Matrix.Rows || a.Columns ~= obj.Matrix.Columns
                s = nuga.validations.Score(Inf, sprintf('shape %d×%d, expected %d×%d', a.Rows, a.Columns, ...
                    obj.Matrix.Rows, obj.Matrix.Columns));
                return;
            end
            if ~a.isFinite()
                s = nuga.validations.Score(Inf, 'non-finite result');
                return;
            end
            if isnan(obj.NaturalScale) || ~(obj.NaturalScale > 0.0)
                % DDMatrix.relativeDistance(a, Matrix), with |Matrix|_F computed once
                difference = a - obj.Matrix;
                d = difference.Norm;
                if isempty(obj.NormCache)
                    obj.NormCache = obj.Matrix.Norm;
                end
                if obj.NormCache > 0.0
                    d = d / obj.NormCache;
                end
                s = nuga.validations.Score(d);
                return;
            end
            difference = a - obj.Matrix;
            s = nuga.validations.Score(difference.Norm / obj.NaturalScale);
        end

        function s = describe(obj)
            %DESCRIBE 'matrix DDMatrix(...)'.
            s = ['matrix ', obj.Matrix.toString()];
        end
    end
end
