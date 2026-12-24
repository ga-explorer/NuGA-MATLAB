classdef SpanValue < nuga.validations.OracleValue
    %SPANVALUE A subspace compared by its span (port of harness.SpanValue).
    %   The basis is orthonormalised on construction; the error is DDMatrix.spanDistance.

    properties (SetAccess = protected)
        Basis           % nuga.validations.DDMatrix, orthonormal columns
        IsZeroBlade     % logical
    end

    methods
        function obj = SpanValue(basis, isZeroBlade)
            %SPANVALUE SpanValue(basis, isZeroBlade).
            obj.Basis = basis.orthonormalize();
            obj.IsZeroBlade = logical(isZeroBlade);
        end

        function s = compare(obj, actual)
            %COMPARE Span distance; structural for the zero blade mismatch or another grade.
            if ~isa(actual, 'nuga.validations.SpanValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            if actual.IsZeroBlade ~= obj.IsZeroBlade
                if obj.IsZeroBlade
                    s = nuga.validations.Score(Inf, 'expected the zero blade');
                else
                    s = nuga.validations.Score(Inf, 'unexpected zero blade');
                end
                return;
            end
            if obj.IsZeroBlade
                s = nuga.validations.Score(0.0);
                return;
            end
            if actual.Basis.Columns ~= obj.Basis.Columns
                s = nuga.validations.Score(Inf, sprintf('grade %d, expected %d', actual.Basis.Columns, obj.Basis.Columns));
                return;
            end
            s = nuga.validations.Score(nuga.validations.DDMatrix.spanDistance(actual.Basis, obj.Basis));
        end

        function s = describe(obj)
            %DESCRIBE 'zero blade' or 'span of grade k'.
            if obj.IsZeroBlade
                s = 'zero blade';
            else
                s = sprintf('span of grade %d', obj.Basis.Columns);
            end
        end
    end
end
