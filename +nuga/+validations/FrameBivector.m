classdef FrameBivector < handle
    %FRAMEBIVECTOR A bivector built in a (scrambled) reference frame (port of the dataclass in quadratic_bivector_suite.py).
    %   f = nuga.validations.FrameBivector(bivector, coefficients, frame, frameInverse, planes)
    %   holds the space bivector, its coefficient matrix C = F*D*F', the frame F and its inverse,
    %   and the planes of D as a 1 x k cell of nuga.validations.FramePlane (Python list). Its
    %   exponential, norm and Pfaffian are known in closed form (QuadraticBivectorSuite).

    properties
        Bivector        % the bivector of the space under test
        Coefficients    % coefficient matrix C = F*D*F'
        Frame           % frame F (columns = scrambled reference axes)
        FrameInverse    % F^-1
        Planes          % 1 x k cell of nuga.validations.FramePlane
    end

    methods
        function obj = FrameBivector(bivector, coefficients, frame, frameInverse, planes)
            %FRAMEBIVECTOR Frame bivector from its parts (planes: cell of FramePlane).
            obj.Bivector = bivector;
            obj.Coefficients = coefficients;
            obj.Frame = frame;
            obj.FrameInverse = frameInverse;
            obj.Planes = planes;
        end
    end
end
