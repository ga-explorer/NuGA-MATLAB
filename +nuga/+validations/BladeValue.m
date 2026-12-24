classdef BladeValue < nuga.validations.OracleValue
    %BLADEVALUE A blade compared through its Plucker coordinates w*det(B(rows, :)) (port of harness.BladeValue).
    %   Plucker is a sym column in the order of OracleKernels.subsets(Dimensions, Grade);
    %   Unoriented compares up to sign.

    properties (SetAccess = protected)
        Dimensions  % n
        Grade       % k
        Plucker     % sym column of Plucker coordinates
        Unoriented  % logical
    end

    methods
        function obj = BladeValue(dimensions, grade, plucker, unoriented)
            %BLADEVALUE BladeValue(dimensions, grade, plucker, unoriented = false).
            if nargin < 4
                unoriented = false;
            end
            obj.Dimensions = dimensions;
            obj.Grade = grade;
            obj.Plucker = plucker(:);
            obj.Unoriented = logical(unoriented);
        end

        function s = compare(obj, actual)
            %COMPARE |a - t| / |t| over the Plucker coordinates (min over the sign when Unoriented).
            %   As Python's zip, coordinates are paired up to the shorter list.
            if ~isa(actual, 'nuga.validations.BladeValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            if actual.Grade ~= obj.Grade
                s = nuga.validations.Score(Inf, sprintf('grade %d, expected %d', actual.Grade, obj.Grade));
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            count = min(numel(obj.Plucker), numel(actual.Plucker));
            if count == 0
                truthNorm = 0.0;
                sumPlus = 0.0;
                sumMinus = 0.0;
            else
                t = obj.Plucker(1:count);
                a = actual.Plucker(1:count);
                td = double(t);
                truthNorm = 0.0;
                for i = 1:count
                    truthNorm = truthNorm + td(i) * td(i);
                end
                d1 = a - t;
                d2 = a + t;
                sumPlus = double(d1.' * d1);
                sumMinus = double(d2.' * d2);
            end
            if obj.Unoriented
                difference = sqrt(min(sumPlus, sumMinus));
            else
                difference = sqrt(sumPlus);
            end
            if ~isfinite(difference)
                s = nuga.validations.Score(Inf, 'non-finite blade');
                return;
            end
            truthNorm = sqrt(truthNorm);
            if truthNorm > 0.0
                s = nuga.validations.Score(difference / truthNorm);
            else
                s = nuga.validations.Score(difference);
            end
        end

        function s = describe(obj)
            %DESCRIBE 'blade of grade k'.
            s = sprintf('blade of grade %d', obj.Grade);
        end
    end

    methods (Static)
        function b = fromBasis(basis, weight, unoriented)
            %FROMBASIS The blade weight * (columns of the DDMatrix basis).
            if nargin < 3
                unoriented = false;
            end
            b = nuga.validations.BladeValue(basis.Rows, basis.Columns, ...
                nuga.validations.OracleKernels.pluckerCoordinates(basis, nuga.validations.DD.dd(weight)), unoriented);
        end
    end
end
