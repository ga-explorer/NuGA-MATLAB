classdef InvariantListValue < nuga.validations.OracleValue
    %INVARIANTLISTVALUE Truth for invariant subspaces of fixed grade whose split of a multiple eigenspace is a choice (port of harness.InvariantListValue).
    %   Each actual subspace must lie in one of the truth Spaces, and the union of the actual
    %   subspaces must span the union of the truth spaces.

    properties (SetAccess = protected)
        Source          % nuga.validations.EigenSetValue
        Spaces          % 1 x k cell of nuga.validations.DDMatrix
        Grade
        ExpectedCount
        AnyAmbiguous
    end

    methods
        function obj = InvariantListValue(source, spaces, grade, expectedCount, anyAmbiguous)
            %INVARIANTLISTVALUE InvariantListValue(source, spaces, grade, expectedCount, anyAmbiguous).
            obj.Source = source;
            obj.Spaces = spaces;
            obj.Grade = grade;
            obj.ExpectedCount = expectedCount;
            obj.AnyAmbiguous = logical(anyAmbiguous);
        end

        function s = compare(obj, actual)
            %COMPARE max(containment residual, span distance of the unions); structural for counts or grades.
            if ~isa(actual, 'nuga.validations.SubspaceListValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            if numel(actual.Bases) ~= obj.ExpectedCount
                s = nuga.validations.Score(Inf, sprintf('%d subspaces, expected %d', numel(actual.Bases), ...
                    obj.ExpectedCount), obj.AnyAmbiguous);
                return;
            end
            if obj.ExpectedCount == 0
                s = nuga.validations.Score(0.0);
                return;
            end
            err = 0.0;
            union = [];
            for k = 1:numel(actual.Bases)
                q = actual.Bases{k}.orthonormalize();
                if q.Columns ~= obj.Grade
                    s = nuga.validations.Score(Inf, sprintf('element of grade %d, expected %d', q.Columns, obj.Grade), ...
                        obj.AnyAmbiguous);
                    return;
                end
                if isempty(obj.Spaces)
                    containment = 1.0;
                else
                    containment = Inf;
                    for j = 1:numel(obj.Spaces)
                        containment = min(containment, nuga.validations.DDMatrix.containmentResidual(obj.Spaces{j}, q));
                    end
                end
                err = max(err, containment);
                if isempty(union)
                    union = q;
                else
                    union = union.append(q);
                end
            end
            truthUnion = [];
            for j = 1:numel(obj.Spaces)
                if isempty(truthUnion)
                    truthUnion = obj.Spaces{j};
                else
                    truthUnion = truthUnion.append(obj.Spaces{j});
                end
            end
            if isempty(truthUnion)
                unionDistance = 1.0;
            else
                unionDistance = nuga.validations.DDMatrix.spanDistance(union, truthUnion);
            end
            if isinf(unionDistance)
                s = nuga.validations.Score(Inf, 'the union spans a space of the wrong dimension', obj.AnyAmbiguous);
                return;
            end
            s = nuga.validations.Score(max(err, unionDistance));
        end

        function d = distance(obj, perturbedTruth)
            %DISTANCE The eigen-set error of the perturbed source (NaN for another type).
            if isa(perturbedTruth, 'nuga.validations.InvariantListValue')
                d = obj.Source.compare(perturbedTruth.Source).Error;
            else
                d = NaN;
            end
        end
    end
end
