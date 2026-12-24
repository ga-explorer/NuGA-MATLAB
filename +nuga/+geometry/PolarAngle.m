classdef PolarAngle
    %POLARANGLE An angle in radians (port of LinFloat64PolarAngle, geometry/_vectors.py).
    %   A value class like the frozen Python dataclass: a = nuga.geometry.PolarAngle(radians).
    %   Two angles are equal (==) when their RadiansValue are equal.

    properties (SetAccess = immutable)
        RadiansValue double   % the angle in radians
    end

    properties (Dependent)
        CosValue   % cos(RadiansValue)
        SinValue   % sin(RadiansValue)
        Cos        % cos(RadiansValue)
        Sin        % sin(RadiansValue)
    end

    methods
        function obj = PolarAngle(radiansValue)
            %POLARANGLE Angle of radiansValue radians.
            if nargin > 0
                obj.RadiansValue = radiansValue;
            end
        end

        function [c, s] = halfPolarAngle(obj)
            %HALFPOLARANGLE [cos(t/2), sin(t/2)] of the angle t.
            h = 0.5 * obj.RadiansValue;
            c = cos(h);
            s = sin(h);
        end

        function v = get.CosValue(obj)
            v = cos(obj.RadiansValue);
        end

        function v = get.SinValue(obj)
            v = sin(obj.RadiansValue);
        end

        function v = get.Cos(obj)
            v = cos(obj.RadiansValue);
        end

        function v = get.Sin(obj)
            v = sin(obj.RadiansValue);
        end

        function tf = eq(a, b)
            %EQ Dataclass equality: both PolarAngle with the same RadiansValue.
            tf = isa(a, 'nuga.geometry.PolarAngle') && isa(b, 'nuga.geometry.PolarAngle') ...
                && a.RadiansValue == b.RadiansValue;
        end

        function s = toString(obj)
            %TOSTRING Python repr of the dataclass, e.g. 'PolarAngle(radians_value=0.5)'.
            s = ['PolarAngle(radians_value=' nuga.PlaneExponential.pyFloatRepr(obj.RadiansValue) ')'];
        end

        function disp(obj)
            %DISP Print toString.
            disp(obj.toString());
        end
    end
end
