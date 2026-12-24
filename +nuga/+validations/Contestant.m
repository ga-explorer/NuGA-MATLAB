classdef Contestant < handle
    %CONTESTANT A representation under test: its names, frame and space (port of harness.Contestant).

    properties (SetAccess = protected)
        Name        % text ('Witt', ...)
        ShortName   % text ('W', ...)
        Frame       % nuga.validations.OracleFrame
        Space       % the library space (nuga.WittQuadraticSpace, ...)
    end

    methods
        function obj = Contestant(name, shortName, frame, space)
            %CONTESTANT Contestant(name, shortName, frame, space).
            obj.Name = name;
            obj.ShortName = shortName;
            obj.Frame = frame;
            obj.Space = space;
        end
    end
end
