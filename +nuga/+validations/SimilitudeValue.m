classdef SimilitudeValue < nuga.validations.OracleValue
    %SIMILITUDEVALUE A similitude by its normals and scale; normals are compared as stored vectors (port of harness.SimilitudeValue).

    properties (SetAccess = protected)
        Normals     % nuga.validations.DDMatrix (columns)
        Scale       % DD scalar
    end

    methods
        function obj = SimilitudeValue(normals, scale)
            %SIMILITUDEVALUE SimilitudeValue(normals, scale).
            obj.Normals = normals;
            if isa(scale, 'sym')
                obj.Scale = scale;
            else
                obj.Scale = nuga.validations.DD.dd(scale);
            end
        end

        function s = compare(obj, actual)
            %COMPARE max(relative scale error, relative distance of the normals).
            if ~isa(actual, 'nuga.validations.SimilitudeValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            if actual.Normals.Columns ~= obj.Normals.Columns || actual.Normals.Rows ~= obj.Normals.Rows
                s = nuga.validations.Score(Inf, sprintf('%d reflections, expected %d', actual.Normals.Columns, ...
                    obj.Normals.Columns));
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if logical(obj.Scale == 0)
                scaleError = abs(double(actual.Scale));
            else
                scaleError = double(abs((actual.Scale - obj.Scale) / obj.Scale));
            end
            if obj.Normals.Columns == 0
                normalsError = 0.0;
            else
                normalsError = nuga.validations.DDMatrix.relativeDistance(actual.Normals, obj.Normals);
            end
            s = nuga.validations.Score(max(scaleError, normalsError));
        end

        function s = describe(obj)
            %DESCRIBE 'similitude k=<reflections> s=<scale>'.
            s = sprintf('similitude k=%d s=%s', obj.Normals.Columns, nuga.validations.DD.describe(obj.Scale));
        end
    end
end
